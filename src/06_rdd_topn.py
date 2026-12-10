# -*- coding: utf-8 -*-
"""
06_rdd_topn.py —— 用 RDD 与 DataFrame 独立计算 Facebook 无向度 Top-N。

用法：
    .venv\\Scripts\\python.exe src\\06_rdd_topn.py

产出：
    results/facebook_rdd_top10.csv
    results/facebook_dataframe_top10.csv
    results/topn_consistency.json
    results/dashboard_data_quality_contract.json
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RAW, RESULTS, load_edges, save_json  # noqa: E402
from spark_session import get_spark  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402


RAW_EDGES = RAW / "facebook_combined.txt.gz"
DATASET = "facebook"


def parse_edge(line):
    """把 SNAP 的 src<TAB>dst 文本行解析为整数二元组，注释和坏行返回 None。"""
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    parts = text.split()
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def save_topn_csv(rows, filename):
    """按项目 CSV 规范写出 dataset,node_id,degree。"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / filename
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "node_id", "degree"])
        for node_id, degree in rows:
            writer.writerow([DATASET, int(node_id), int(degree)])
    print("  已写出 %s（%d 行）" % (path.relative_to(RESULTS.parent), len(rows)))
    return path


def compare_topn(rdd_rows, dataframe_rows):
    """检查顺序、节点和度数，并保留任何差异供 JSON 和终端输出查看。"""
    rdd_nodes = [int(node) for node, _ in rdd_rows]
    dataframe_nodes = [int(node) for node, _ in dataframe_rows]
    rdd_degrees = [int(degree) for _, degree in rdd_rows]
    dataframe_degrees = [int(degree) for _, degree in dataframe_rows]

    rdd_degree_map = dict(rdd_rows)
    dataframe_degree_map = dict(dataframe_rows)
    common_nodes = sorted(set(rdd_degree_map) & set(dataframe_degree_map))
    different_nodes = [
        {
            "node_id": int(node),
            "rdd_degree": int(rdd_degree_map[node]),
            "dataframe_degree": int(dataframe_degree_map[node]),
        }
        for node in common_nodes
        if rdd_degree_map[node] != dataframe_degree_map[node]
    ]

    return {
        "rdd_rows": len(rdd_rows),
        "dataframe_rows": len(dataframe_rows),
        "same_nodes": rdd_nodes == dataframe_nodes,
        "same_degrees": rdd_degrees == dataframe_degrees,
        "same_ranked_pairs": rdd_rows == dataframe_rows,
        "nodes_only_in_rdd": sorted(set(rdd_nodes) - set(dataframe_nodes)),
        "nodes_only_in_dataframe": sorted(set(dataframe_nodes) - set(rdd_nodes)),
        "different_degrees": different_nodes,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="RDD 与 DataFrame 对照计算 Facebook Top-N")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--driver-memory", default="4g")
    parser.add_argument("--partitions", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.topk <= 0:
        raise SystemExit("--topk 必须大于 0")
    if not RAW_EDGES.exists():
        raise SystemExit(
            "找不到 %s，先运行：python src/download_data.py --dataset facebook"
            % RAW_EDGES.relative_to(RAW.parent.parent)
        )

    spark = get_spark(
        "06_rdd_topn",
        driver_memory=args.driver_memory,
        shuffle_partitions=args.partitions,
        with_graphframes=False,
    )

    # 第一部分：严格使用 RDD 算子 map / reduceByKey / takeOrdered。
    raw_lines = spark.read.text(str(RAW_EDGES)).rdd.map(lambda row: row.value)
    edge_rdd = (
        raw_lines
        .map(parse_edge)
        .filter(lambda edge: edge is not None)
        .cache()
    )
    edge_count = edge_rdd.count()
    degree_rdd = (
        edge_rdd
        .flatMap(lambda edge: ((edge[0], 1), (edge[1], 1)))
        .reduceByKey(lambda left, right: left + right)
    )
    node_count = degree_rdd.keys().distinct().count()
    rdd_rows = [
        (int(node), int(degree))
        for node, degree in degree_rdd.takeOrdered(
            args.topk, key=lambda item: (-item[1], item[0])
        )
    ]
    save_topn_csv(rdd_rows, "facebook_rdd_top10.csv")

    # 第二部分：在已清洗 parquet 上用 DataFrame API 独立重算。
    parquet_edges = load_edges(spark, DATASET)
    degree_dataframe = (
        parquet_edges.select(F.col("src").alias("node_id"))
        .unionByName(parquet_edges.select(F.col("dst").alias("node_id")))
        .groupBy("node_id")
        .count()
        .withColumnRenamed("count", "degree")
    )
    parquet_edge_count = parquet_edges.count()
    parquet_node_count = degree_dataframe.count()
    dataframe_rows = [
        (int(row["node_id"]), int(row["degree"]))
        for row in (
            degree_dataframe
            .orderBy(F.desc("degree"), F.asc("node_id"))
            .limit(args.topk)
            .collect()
        )
    ]
    save_topn_csv(dataframe_rows, "facebook_dataframe_top10.csv")

    # 第三部分：一致性证据。所有差异都进入 JSON，便于失败时定位。
    comparison = compare_topn(rdd_rows, dataframe_rows)
    comparison.update({
        "dataset": DATASET,
        "graph_type": "undirected",
        "degree_mode": "both_endpoints_count_once",
        "topk": args.topk,
        "rdd_edge_count": int(edge_count),
        "rdd_node_count": int(node_count),
        "dataframe_edge_count": int(parquet_edge_count),
        "dataframe_node_count": int(parquet_node_count),
        "rdd_topn": [
            {"node_id": node, "degree": degree} for node, degree in rdd_rows
        ],
        "dataframe_topn": [
            {"node_id": node, "degree": degree} for node, degree in dataframe_rows
        ],
        "source_raw": RAW_EDGES.relative_to(RAW.parent.parent).as_posix(),
        "source_parquet": "data/parquet/facebook/edges",
    })
    save_json(comparison, "topn_consistency")

    # 给 6 号的数据质量面板一份稳定、全部为项目相对路径的接入清单。
    dashboard_contract = {
        "dataset": DATASET,
        "panel": "data_quality",
        "graph_type": "undirected",
        "topn_consistent": all(
            comparison[key]
            for key in ("same_nodes", "same_degrees", "same_ranked_pairs")
        ),
        "top_nodes": [
            {"node_id": node, "degree": degree} for node, degree in rdd_rows
        ],
        "files": {
            "rdd_top10": "results/facebook_rdd_top10.csv",
            "dataframe_top10": "results/facebook_dataframe_top10.csv",
            "consistency": "results/topn_consistency.json",
            "facebook_summary": "results/facebook_summary.json",
            "livejournal_summary": "results/livejournal_summary.json",
            "facebook_degree_summary": "results/facebook_degree_summary.json",
            "facebook_components_summary": "results/facebook_components_summary.json",
            "livejournal_components_summary": "results/livejournal_components_summary.json",
            "facebook_circles_summary": "results/facebook_circles_summary.json",
        },
    }
    save_json(dashboard_contract, "dashboard_data_quality_contract")

    spark.stop()

    print("\n===== Top-N 一致性 =====")
    for node, degree in rdd_rows:
        print("  节点 %-5d 无向度 %d" % (node, degree))
    print("  同节点：%s；同度数：%s；同顺序：%s" % (
        comparison["same_nodes"],
        comparison["same_degrees"],
        comparison["same_ranked_pairs"],
    ))
    return 0 if all(
        comparison[key]
        for key in ("same_nodes", "same_degrees", "same_ranked_pairs")
    ) else 1


if __name__ == "__main__":
    sys.exit(main())
