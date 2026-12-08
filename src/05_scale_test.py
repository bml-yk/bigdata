# -*- coding: utf-8 -*-
"""
05_scale_test.py —— 规模-耗时曲线（大数据课的核心实验）。

固定一个工作量（读边表 + 度数聚合），只改数据量，测耗时。
这样画出来的曲线回答的是："这个规模到底需不需要分布式？"

跑法：
    .venv\\Scripts\\python.exe src\\05_scale_test.py --dataset livejournal
    .venv\\Scripts\\python.exe src\\05_scale_test.py --dataset facebook   # 先在这上面验证脚本

产出：
    results/<tag>_scale.csv    比例、边数、耗时、吞吐
    figures/<tag>_scale.png    规模-耗时曲线（双对数）

注意：
    - 第一次跑包含 JVM 预热，脚本会先跑一次 1% 当热身，结果不计入
    - 想对比"单机 vs 分布式"，把 --master 改成 local[1] 和 local[8] 各跑一次
    - 加 --physical-shards 后，先把边表写成固定数量的哈希分片，再按比例
      读取对应分片。这样实际读入量随比例变化，而不是每次都扫描全表再过滤。
负责人填写区：
    TODO 1  加一条 igraph 的单机基线，找交叉点
    TODO 2  扫描 spark.sql.shuffle.partitions，做调参-性能表
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import get_spark  # noqa: E402
from common import PARQUET, load_edges, save_csv  # noqa: E402
import plot_style as ps  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402


def one_run(edges, frac, physical_shards=False):
    """在给定比例上跑一次固定工作量，返回 (边数, 秒数)。"""
    if physical_shards or frac >= 1.0:
        sub = edges
    else:
        k = max(1, int(round(frac * 1000)))
        sub = edges.filter(
            F.pmod(F.hash(F.concat_ws("#", F.col("src"), F.col("dst"))), 1000) < k
        )

    t = time.perf_counter()
    n = sub.count()                                  # 扫一遍
    deg = sub.groupBy("src").count()                 # shuffle 聚合
    top = deg.orderBy(F.desc("count")).limit(10).collect()  # 取回结果，触发执行
    elapsed = time.perf_counter() - t
    return n, elapsed, len(top)


def shard_root(tag):
    return PARQUET / tag / "_scale_buckets"


def ensure_shards(spark, tag, bucket_count):
    """把边表写成固定数量的哈希分片，供物理规模实验复用。"""
    root = shard_root(tag)
    marker = root / "_SUCCESS"
    existing = list(root.glob("_scale_bucket=*")) if root.exists() else []
    if marker.exists() and len(existing) == bucket_count:
        print("复用物理分片：%s" % root)
        return root

    print("构建 %d 个物理分片：%s" % (bucket_count, root))
    edges = load_edges(spark, tag)
    bucketed = edges.withColumn(
        "_scale_bucket",
        F.pmod(F.hash(F.concat_ws("#", F.col("src"), F.col("dst"))), bucket_count),
    )
    (
        bucketed
        .repartition(bucket_count, "_scale_bucket")
        .write
        .mode("overwrite")
        .partitionBy("_scale_bucket")
        .parquet(str(root))
    )
    return root


def load_physical_fraction(spark, root, frac, bucket_count):
    """只读入选中的分片目录，使物理 I/O 与目标比例同步变化。"""
    n_buckets = max(1, min(bucket_count, int(round(frac * bucket_count))))
    if n_buckets == bucket_count:
        path = str(root)
        frame = spark.read.parquet(path)
    else:
        paths = [root / ("_scale_bucket=%d" % bucket) for bucket in range(n_buckets)]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError("物理分片不完整：" + ", ".join(missing[:3]))
        frame = spark.read.parquet(*[str(item) for item in paths])

    return frame.selectExpr("cast(src as long) as src", "cast(dst as long) as dst")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="livejournal")
    ap.add_argument("--fracs", default="0.01,0.05,0.1,0.25,0.5,1.0")
    ap.add_argument("--master", default="local[*]", help="如 local[1] / local[4] / local[8]")
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument("--partitions", type=int, default=400)
    ap.add_argument(
        "--physical-shards",
        action="store_true",
        help="按物理分片读取不同比例数据，避免每次扫描全表后过滤",
    )
    ap.add_argument("--bucket-count", type=int, default=100)
    args = ap.parse_args()

    tag = args.dataset
    fracs = [float(x) for x in args.fracs.split(",") if x.strip()]

    spark = get_spark("05_scale_" + tag, master=args.master,
                      driver_memory=args.driver_memory,
                      shuffle_partitions=args.partitions)
    root = None
    edges = None
    if args.physical_shards:
        root = ensure_shards(spark, tag, args.bucket_count)
    else:
        edges = load_edges(spark, tag).cache()

    print("热身 …")
    if args.physical_shards:
        warm = load_physical_fraction(
            spark, root, min(fracs), args.bucket_count
        ).cache()
        one_run(warm, 1.0, physical_shards=True)
        warm.unpersist()
    else:
        one_run(edges, min(fracs))
    print("热身完成，开始正式测量\n")

    rows = []
    for frac in fracs:
        if args.physical_shards:
            current = load_physical_fraction(
                spark, root, frac, args.bucket_count
            )
            n, sec, _ = one_run(current, 1.0, physical_shards=True)
        else:
            n, sec, _ = one_run(edges, frac)
        rows.append({
            "dataset": tag,
            "master": args.master,
            "frac": frac,
            "edges": n,
            "seconds": round(sec, 2),
            "edges_per_sec": int(n / sec) if sec > 0 else None,
        })
        print("  %5.1f%%  边 %-12d 耗时 %7.2f 秒" % (frac * 100, n, sec))

    import pandas as pd
    df = pd.DataFrame(rows)
    save_csv(df, "%s_scale_%s" % (tag, args.master.replace("[", "").replace("]", "").replace("*", "all")))

    ps.setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(df["edges"], df["seconds"], marker="o", color=ps.COLORS[0])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("处理边数")
    ax.set_ylabel("耗时（秒）")
    ax.set_title("%s 规模-耗时曲线（%s）" % (tag, args.master))
    ps.savefig(fig, "%s_scale.png" % tag)

    print("\n===== 规模实验结论 =====")
    small, large = df.iloc[0], df.iloc[-1]
    ratio_edges = large["edges"] / max(small["edges"], 1)
    ratio_time = large["seconds"] / max(small["seconds"], 0.01)
    print("  边数增长 %.1f 倍，耗时增长 %.1f 倍" % (ratio_edges, ratio_time))
    print("  若两者接近线性，说明当前规模下扩容主要靠加机器；"
          "若耗时增长远小于边数增长，说明固定开销（启动、调度）占比很高")

    spark.stop()


if __name__ == "__main__":
    main()
