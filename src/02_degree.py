# -*- coding: utf-8 -*-
"""
02_degree.py —— 度分布与"大 V"识别。

跑法：
    .venv\\Scripts\\python.exe src\\02_degree.py --dataset facebook
    .venv\\Scripts\\python.exe src\\02_degree.py --dataset livejournal

产出：
    results/facebook_degree_dist.csv     Facebook 无向度分布
    results/facebook_top<k>.csv          Facebook 无向度前 k 的节点
    results/livejournal_degree_dist_out.csv  LiveJournal 出度分布
    results/livejournal_degree_dist_in.csv   LiveJournal 入度分布
    results/livejournal_top<k>.csv       LiveJournal 出度前 k 的节点
    results/<tag>_degree_summary.json    最大度、分位数、头部占比
    figures/<tag>_degree_dist.png        双对数散点图

负责人填写区：
    TODO 1  幂律拟合：用 log-log 线性回归求 α，或装 powerlaw 包求 α 与 KS 距离
    TODO 2  判断这段长尾到底像不像幂律，把结论写进 results/<tag>_degree_summary.json
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import get_spark  # noqa: E402
from common import load_edges, save_csv, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402


def weighted_quantile(pdf, count_col, probabilities):
    """从“度数 -> 节点数”表计算稳定的 lower 分位数。"""
    ordered = pdf.sort_values("degree")
    total = ordered[count_col].sum()
    cumulative = ordered[count_col].cumsum()
    result = []
    for probability in probabilities:
        target = probability * total
        index = cumulative[cumulative >= target].index[0]
        result.append(float(ordered.loc[index, "degree"]))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="livejournal", help="parquet 的 tag，如 facebook / livejournal")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument("--partitions", type=int, default=400)
    args = ap.parse_args()
    tag = args.dataset
    dataset = tag.split("_", 1)[0]
    t0 = time.perf_counter()

    spark = get_spark("02_degree_" + tag, driver_memory=args.driver_memory,
                      shuffle_partitions=args.partitions)

    edges = load_edges(spark, tag).cache()
    n_edges = edges.count()
    n_nodes = edges.select("src").union(edges.select("dst")).distinct().count()
    print("[%.1fs] 边 %d / 节点 %d" % (time.perf_counter() - t0, n_edges, n_nodes))

    if dataset == "facebook":
        # Facebook 是好友关系，每条无向边给两个端点各贡献 1 度；
        # 禁止再以 out_degree / in_degree 作为正式字段。
        degree = (
            edges.select(F.col("src").alias("node_id"))
            .union(edges.select(F.col("dst").alias("node_id")))
            .groupBy("node_id")
            .count()
            .withColumnRenamed("count", "degree")
            .cache()
        )

        dist = (
            degree.groupBy("degree")
            .count()
            .withColumnRenamed("count", "node_count")
            .orderBy("degree")
            .toPandas()
        )
        dist.insert(0, "kind", "undirected")
        dist.insert(0, "dataset", tag)
        save_csv(dist, "%s_degree_dist" % tag)

        top = (
            degree.orderBy(F.desc("degree"), F.asc("node_id"))
            .limit(args.topk)
            .toPandas()
        )
        top.insert(0, "dataset", tag)
        save_csv(top, "%s_top%d" % (tag, args.topk))

        qs = weighted_quantile(dist, "node_count", [0.5, 0.9, 0.99, 0.999])
        max_degree = degree.agg(F.max("degree")).collect()[0][0]
        avg_degree = round(2 * n_edges / n_nodes, 3) if n_nodes else None
        summary = {
            "dataset": tag,
            "graph_type": "undirected",
            "edges": n_edges,
            "nodes": n_nodes,
            "avg_degree": avg_degree,
            "max_degree": max_degree,
            "degree_quantiles": {
                "p50": qs[0], "p90": qs[1], "p99": qs[2], "p999": qs[3]
            },
            "power_law_alpha": None,   # TODO 1
            "power_law_ks": None,      # TODO 1
        }
        figure_dist = dist
        figure_count_col = "node_count"
        x_label = "无向度 k"
        title = "Facebook 无向度分布（双对数）"
        summary_label = "平均无向度 %.3f，最大无向度 %d" % (avg_degree, max_degree)
    else:
        out_deg = edges.groupBy("src").count().withColumnRenamed("count", "degree").cache()
        in_deg = edges.groupBy("dst").count().withColumnRenamed("count", "degree").cache()

        for name, df in (("out", out_deg), ("in", in_deg)):
            dist = (df.groupBy("degree").count()
                    .withColumnRenamed("count", "node_count")
                    .orderBy("degree"))
            pdf = dist.toPandas()
            pdf.insert(0, "dataset", tag)
            pdf.insert(1, "direction", name)
            save_csv(pdf, "%s_degree_dist_%s" % (tag, name))

        top = (out_deg.orderBy(F.desc("degree"), F.asc("src")).limit(args.topk)
               .withColumnRenamed("src", "node_id")
               .withColumnRenamed("degree", "out_degree")
               .toPandas())
        top.insert(0, "dataset", tag)
        save_csv(top, "%s_top%d" % (tag, args.topk))

        qs = out_deg.approxQuantile("degree", [0.5, 0.9, 0.99, 0.999], 0.001)
        max_out = out_deg.agg(F.max("degree")).collect()[0][0]
        max_in = in_deg.agg(F.max("degree")).collect()[0][0]
        head_edges = (out_deg.filter(F.col("degree") >= qs[3])
                      .agg(F.sum("degree")).collect()[0][0] or 0)
        head_share = head_edges / n_edges if n_edges else 0
        summary = {
            "dataset": tag,
            "graph_type": "directed",
            "edges": n_edges,
            "nodes": n_nodes,
            "avg_out_degree": round(n_edges / n_nodes, 3) if n_nodes else None,
            "max_out_degree": max_out,
            "max_in_degree": max_in,
            "out_degree_quantiles": {
                "p50": qs[0], "p90": qs[1], "p99": qs[2], "p999": qs[3]
            },
            "top_0.1pct_node_edge_share": round(head_share, 4),
            "power_law_alpha": None,   # TODO 1
            "power_law_ks": None,      # TODO 1
        }
        figure_dist = out_deg.groupBy("degree").count().orderBy("degree").toPandas()
        figure_count_col = "count"
        x_label = "出度 k"
        title = "%s 出度分布（双对数）" % tag
        summary_label = "平均出度 %.3f，最大出度 %d，最大入度 %d" % (
            summary["avg_out_degree"], max_out, max_in
        )

    save_json(summary, "%s_degree_summary" % tag)

    ps.loglog_scatter(
        figure_dist["degree"], figure_dist[figure_count_col],
        xlabel=x_label, ylabel="度数为 k 的节点数 P(k)",
        title=title,
        name="%s_degree_dist.png" % tag,
    )

    print("\n===== 度分布结论 =====")
    print("  " + summary_label)
    print("  中位数 %s，p99 %s" % (qs[0], qs[2]))
    print("  总耗时 %.1f 秒" % (time.perf_counter() - t0))

    spark.stop()


if __name__ == "__main__":
    main()
