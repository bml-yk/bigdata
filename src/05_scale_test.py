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
from common import load_edges, save_csv  # noqa: E402
import plot_style as ps  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402


def one_run(edges, frac):
    """在给定比例上跑一次固定工作量，返回 (边数, 秒数)。"""
    if frac >= 1.0:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="livejournal")
    ap.add_argument("--fracs", default="0.01,0.05,0.1,0.25,0.5,1.0")
    ap.add_argument("--master", default="local[*]", help="如 local[1] / local[4] / local[8]")
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument("--partitions", type=int, default=400)
    args = ap.parse_args()

    tag = args.dataset
    fracs = [float(x) for x in args.fracs.split(",") if x.strip()]

    spark = get_spark("05_scale_" + tag, master=args.master,
                      driver_memory=args.driver_memory,
                      shuffle_partitions=args.partitions)
    edges = load_edges(spark, tag).cache()

    print("热身 …")
    one_run(edges, min(fracs))
    print("热身完成，开始正式测量\n")

    rows = []
    for frac in fracs:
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