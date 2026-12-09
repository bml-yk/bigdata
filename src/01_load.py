# -*- coding: utf-8 -*-
"""
01_load.py —— 把 SNAP 的原始边表清洗成 parquet，并输出一份体检报告。

用法示例：
    .venv\\Scripts\\python.exe src\\01_load.py --dataset facebook
    .venv\\Scripts\\python.exe src\\01_load.py --dataset livejournal
    .venv\\Scripts\\python.exe src\\01_load.py --dataset livejournal --sample-frac 0.1 --sample-mode edge

产出：
    data/parquet/<名字>/edges      列 src, dst（long）
    data/parquet/<名字>/vertices   列 id（long）
    results/<名字>_summary.json    规模与度分布体检（Facebook 使用无向 degree）
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_session import get_spark  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
PARQUET = PROJECT_ROOT / "data" / "parquet"
RESULTS = PROJECT_ROOT / "results"

DATASETS = {
    "livejournal": RAW / "soc-LiveJournal1.txt.gz",
    "facebook": RAW / "facebook_combined.txt.gz",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--sample-frac", type=float, default=1.0,
                   help="抽样比例，1.0 表示全量。0.1 = 取 10%%")
    p.add_argument("--sample-mode", choices=["edge", "node"], default="edge",
                   help="edge=按边抽（边数线性下降，图会碎）；node=按节点抽（结构更完整，边数按平方下降）")
    p.add_argument("--dedup", action="store_true", help="去重边，全量下开销很大，默认不做")
    p.add_argument("--no-vertices", action="store_true", help="跳过顶点表构建")
    p.add_argument("--driver-memory", default="6g")
    p.add_argument("--partitions", type=int, default=400)
    return p.parse_args()


def tag_of(args):
    """输出目录名：全量就叫 livejournal，抽样叫 livejournal_e10（边抽 10%）"""
    if args.sample_frac >= 1.0:
        return args.dataset
    pct = int(round(args.sample_frac * 100))
    return "%s_%s%d" % (args.dataset, "e" if args.sample_mode == "edge" else "n", pct)


def main():
    args = parse_args()
    tag = tag_of(args)
    src_path = DATASETS[args.dataset]
    if not src_path.exists():
        raise SystemExit("数据文件不存在：" + str(src_path))

    t0 = time.perf_counter()
    spark = get_spark("01_load_" + tag, driver_memory=args.driver_memory,
                      shuffle_partitions=args.partitions)
    print("[%.1fs] Spark %s 启动完成" % (time.perf_counter() - t0, spark.version))

    # ---------- 1. 读文本，跳注释行 ----------
    t = time.perf_counter()
    raw = spark.read.text(str(src_path))
    total_lines = raw.count()
    print("[%.1fs] 原始行数（含注释）: %d" % (time.perf_counter() - t, total_lines))

    # SNAP 的边表是 "src<TAB>dst" 或 "src dst"，统一按任意空白切分
    parts = F.split(F.trim(F.col("value")), r"\s+")
    base = (
        raw.filter(~F.col("value").startswith("#"))
        .select(parts.getItem(0).cast("long").alias("src"),
                parts.getItem(1).cast("long").alias("dst"))
        .filter(F.col("src").isNotNull() & F.col("dst").isNotNull())
    )
    edges = base.dropDuplicates(["src", "dst"]) if args.dedup else base

    # ---------- 2. 抽样（用 hash，保证每次跑结果一致） ----------
    if args.sample_frac < 1.0:
        k = max(1, int(round(args.sample_frac * 1000)))
        if args.sample_mode == "edge":
            cond = F.pmod(F.hash(F.concat_ws("#", F.col("src"), F.col("dst"))), 1000) < k
        else:
            cond = ((F.pmod(F.hash(F.col("src")), 1000) < k) &
                    (F.pmod(F.hash(F.col("dst")), 1000) < k))
        edges = edges.filter(cond)
        print("已抽样：%s 模式，比例 %.0f%%" % (args.sample_mode, args.sample_frac * 100))

    edges.cache()
    t = time.perf_counter()
    n_edges = edges.count()
    print("[%.1fs] 清洗后边数: %d" % (time.perf_counter() - t, n_edges))

    # ---------- 3. 落 parquet ----------
    t = time.perf_counter()
    out_edges = PARQUET / tag / "edges"
    edges.write.mode("overwrite").parquet(str(out_edges))
    print("[%.1fs] 边表已写入 %s" % (time.perf_counter() - t, out_edges))

    # ---------- 4. 顶点表 ----------
    n_nodes = max_id = min_id = None
    if not args.no_vertices:
        t = time.perf_counter()
        nodes = edges.select(F.col("src").alias("id")).union(
            edges.select(F.col("dst").alias("id"))).distinct()
        out_v = PARQUET / tag / "vertices"
        nodes.write.mode("overwrite").parquet(str(out_v))
        stats = nodes.select(F.count("id").alias("n"),
                             F.min("id").alias("mn"),
                             F.max("id").alias("mx")).collect()[0]
        n_nodes, min_id, max_id = stats["n"], stats["mn"], stats["mx"]
        print("[%.1fs] 顶点数 %d，ID 范围 [%s, %s]，已写入 %s"
              % (time.perf_counter() - t, n_nodes, min_id, max_id, out_v))

    # ---------- 5. 度分布体检 ----------
    # Facebook 是好友关系，必须按无向图统计：每条边的两个端点各得 1 度。
    # LiveJournal 是关注关系，保留 src -> dst 的出度和入度。
    t = time.perf_counter()
    if args.dataset == "facebook":
        degree = (
            edges.select(F.col("src").alias("node_id"))
            .union(edges.select(F.col("dst").alias("node_id")))
            .groupBy("node_id")
            .count()
            .withColumnRenamed("count", "degree")
        )
        max_degree = degree.agg(F.max("degree")).collect()[0][0]
        if n_nodes is None:
            n_nodes = degree.count()
        print("[%.1fs] 无向度统计完成：最大度 %d" % (time.perf_counter() - t, max_degree))
    else:
        out_deg = edges.groupBy("src").count()
        in_deg = edges.groupBy("dst").count()
        max_out = out_deg.agg(F.max("count")).collect()[0][0]
        max_in = in_deg.agg(F.max("count")).collect()[0][0]
        top_out = out_deg.orderBy(F.desc("count"), F.asc("src")).limit(10).toPandas()
        print("[%.1fs] 有向度统计完成：最大出度 %d，最大入度 %d"
              % (time.perf_counter() - t, max_out, max_in))
        print("出度 Top5：")
        print(top_out.head(5).to_string(index=False))

    # ---------- 6. 报告 ----------
    RESULTS.mkdir(parents=True, exist_ok=True)
    dense = None
    if n_nodes is not None and max_id is not None:
        dense = bool(min_id == 0 and max_id + 1 == n_nodes)

    summary = {
        "dataset": args.dataset,
        "tag": tag,
        "graph_type": "undirected" if args.dataset == "facebook" else "directed",
        "sample_frac": args.sample_frac,
        "sample_mode": args.sample_mode if args.sample_frac < 1.0 else None,
        "dedup": args.dedup,
        "raw_lines_including_comments": total_lines,
        "edges": n_edges,
        "nodes": n_nodes,
        "min_id": min_id,
        "max_id": max_id,
        "ids_dense": dense,
    }
    if args.dataset == "facebook":
        summary.update({
            "max_degree": max_degree,
            "avg_degree": round(2 * n_edges / n_nodes, 3) if n_nodes else None,
        })
    else:
        summary.update({
            "max_out_degree": max_out,
            "max_in_degree": max_in,
            "avg_out_degree": round(n_edges / n_nodes, 3) if n_nodes else None,
        })
    with open(RESULTS / (tag + "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== 体检报告 %s =====" % tag)
    for k, v in summary.items():
        print("  %-28s %s" % (k, v))
    print("\n总耗时 %.1f 秒" % (time.perf_counter() - t0))

    spark.stop()


if __name__ == "__main__":
    main()
