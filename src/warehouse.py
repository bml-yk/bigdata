# -*- coding: utf-8 -*-
"""
warehouse.py —— 在已清洗的 parquet 上构建 Spark SQL 汇总层。

数据分层：
    ODS：SNAP 原始文本文件，保留在 data/raw/
    DWD：01_load.py 生成的 edges、vertices parquet
    ADS：度分布、Top 节点和汇总指标

用法：
    .venv\\Scripts\\python.exe src\\warehouse.py --dataset facebook
    .venv\\Scripts\\python.exe src\\warehouse.py --dataset livejournal
    .venv\\Scripts\\python.exe src\\warehouse.py --dataset livejournal_e1 --topk 10

产出：
    data/parquet/<tag>/ads/degree_distribution
    data/parquet/<tag>/ads/top_nodes
    results/<tag>_warehouse_summary.json
    results/<tag>_warehouse_top10.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import get_spark  # noqa: E402
from common import (  # noqa: E402
    EXPECTED,
    PARQUET,
    PROJECT_ROOT,
    load_edges,
    load_vertices,
    save_csv,
    save_json,
)

from pyspark.sql import functions as F  # noqa: E402


DATASET_DIRECTION = {
    "facebook": False,
    "livejournal": True,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        help="parquet tag，例如 facebook、livejournal、livejournal_e1",
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--driver-memory", default="6g")
    parser.add_argument("--partitions", type=int, default=400)
    return parser.parse_args()


def base_dataset(tag):
    return tag.split("_", 1)[0]


def main():
    args = parse_args()
    tag = args.dataset
    dataset = base_dataset(tag)
    if dataset not in DATASET_DIRECTION:
        raise SystemExit("不支持的数据集：" + tag)

    directed = DATASET_DIRECTION[dataset]
    t0 = time.perf_counter()
    spark = get_spark(
        "warehouse_" + tag,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.partitions,
        with_graphframes=False,
    )
    print("[%.1fs] Spark %s 启动完成" % (time.perf_counter() - t0, spark.version))

    edges = load_edges(spark, tag).cache()
    vertices = load_vertices(spark, tag).cache()
    edges.createOrReplaceTempView("ods_edges")
    vertices.createOrReplaceTempView("dwd_vertices")

    # DWD 校验：统一从 Spark SQL 读取已清洗数据。
    n_edges = spark.sql("SELECT COUNT(*) AS n FROM ods_edges").first()["n"]
    n_nodes = spark.sql("SELECT COUNT(*) AS n FROM dwd_vertices").first()["n"]
    print("DWD 规模：%d 条边 / %d 个节点" % (n_edges, n_nodes))

    ads_root = PARQUET / tag / "ads"
    if directed:
        degree = spark.sql(
            """
            SELECT src AS node_id, COUNT(*) AS degree
            FROM ods_edges
            GROUP BY src
            """
        ).cache()
        in_degree = spark.sql(
            """
            SELECT dst AS node_id, COUNT(*) AS degree
            FROM ods_edges
            GROUP BY dst
            """
        ).cache()
        degree.createOrReplaceTempView("ads_out_degree")
        in_degree.createOrReplaceTempView("ads_in_degree")

        degree_distribution = spark.sql(
            """
            SELECT 'out' AS direction, degree, COUNT(*) AS node_count
            FROM ads_out_degree
            GROUP BY degree
            UNION ALL
            SELECT 'in' AS direction, degree, COUNT(*) AS node_count
            FROM ads_in_degree
            GROUP BY degree
            """
        )
        max_degree = degree.agg(F.max("degree")).first()[0]
        max_in_degree = in_degree.agg(F.max("degree")).first()[0]
        graph_type = "directed"
        avg_degree = round(n_edges / n_nodes, 3) if n_nodes else None
    else:
        degree = spark.sql(
            """
            SELECT node_id, COUNT(*) AS degree
            FROM (
                SELECT src AS node_id FROM ods_edges
                UNION ALL
                SELECT dst AS node_id FROM ods_edges
            )
            GROUP BY node_id
            """
        ).cache()
        degree.createOrReplaceTempView("ads_degree")

        degree_distribution = spark.sql(
            """
            SELECT degree, COUNT(*) AS node_count
            FROM ads_degree
            GROUP BY degree
            """
        )
        max_degree = degree.agg(F.max("degree")).first()[0]
        max_in_degree = None
        graph_type = "undirected"
        avg_degree = round(2 * n_edges / n_nodes, 3) if n_nodes else None

    quantiles = degree.approxQuantile("degree", [0.5, 0.9, 0.99, 0.999], 0.001)
    top_nodes = degree.orderBy(F.desc("degree")).limit(args.topk)

    degree_distribution.write.mode("overwrite").parquet(
        str(ads_root / "degree_distribution")
    )
    top_nodes.write.mode("overwrite").parquet(str(ads_root / "top_nodes"))

    top_pdf = top_nodes.toPandas()
    top_pdf.insert(0, "dataset", tag)
    save_csv(top_pdf, "%s_warehouse_top%d" % (tag, args.topk))

    summary = {
        "dataset": dataset,
        "tag": tag,
        "graph_type": graph_type,
        "nodes": n_nodes,
        "edges": n_edges,
        "max_degree": max_degree,
        "avg_degree": avg_degree,
        "degree_quantiles": {
            "p50": quantiles[0],
            "p90": quantiles[1],
            "p99": quantiles[2],
            "p999": quantiles[3],
        },
        "expected": EXPECTED.get(dataset),
        "ads": {
            "degree_distribution": (
                ads_root / "degree_distribution"
            ).relative_to(PROJECT_ROOT).as_posix(),
            "top_nodes": (
                ads_root / "top_nodes"
            ).relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    if directed:
        summary["max_in_degree"] = max_in_degree
    save_json(summary, "%s_warehouse_summary" % tag)

    print("\n===== 数据仓库汇总 %s =====" % tag)
    for key, value in summary.items():
        print("  %-20s %s" % (key, value))
    print("\n总耗时 %.1f 秒" % (time.perf_counter() - t0))

    spark.stop()


if __name__ == "__main__":
    main()
