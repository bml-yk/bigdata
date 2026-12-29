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

幂律拟合口径：
    - 仅使用正度数节点，不使用 log-log 普通线性回归代替；
    - 对每个候选 x_min，用离散幂律 MLE 估计 alpha；
    - 以理论离散生存函数与经验生存函数之间的最大距离作为 KS；
    - 在所有尾部节点数不少于 50 的候选中，选择 KS 最小的 x_min。
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import get_spark  # noqa: E402
from common import load_edges, load_vertices, save_csv, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

import numpy as np  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402


def hurwitz_zeta(s, a, terms=12):
    """用 Euler-Maclaurin 展开计算 Hurwitz zeta，满足 s>1、a>0。"""
    if s <= 1:
        raise ValueError("s 必须大于 1")
    values = np.asarray(a, dtype=float)
    if np.any(values <= 0):
        raise ValueError("a 必须大于 0")
    offsets = np.arange(terms, dtype=float)
    grid = values.reshape(-1, 1) + offsets.reshape(1, -1)
    total = np.sum(np.power(grid, -s), axis=1)
    z = values + terms
    total += np.power(z, 1.0 - s) / (s - 1.0)
    total += 0.5 * np.power(z, -s)
    corrections = (
        (1.0 / 12.0, 1),
        (-1.0 / 720.0, 3),
        (1.0 / 30240.0, 5),
        (-1.0 / 1209600.0, 7),
        (1.0 / 47900160.0, 9),
    )
    for coefficient, order in corrections:
        rising = 1.0
        for offset in range(order):
            rising *= s + offset
        total += coefficient * rising * np.power(z, -s - order)
    if np.ndim(a) == 0:
        return float(total[0])
    return total


def _maximize_golden(function, lower, upper, iterations=60):
    """一维单峰函数最大化，用于离散幂律 MLE。"""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left, right = float(lower), float(upper)
    c = right - ratio * (right - left)
    d = left + ratio * (right - left)
    fc, fd = function(c), function(d)
    for _ in range(iterations):
        if fc < fd:
            left = c
            c, fc = d, fd
            d = left + ratio * (right - left)
            fd = function(d)
        else:
            right = d
            d, fd = c, fc
            c = right - ratio * (right - left)
            fc = function(c)
    return (left + right) / 2.0


def estimate_discrete_alpha(degrees, counts, lower=1.01, upper=8.0):
    """离散幂律 MLE：P(k) ∝ k^-alpha，k >= x_min。"""
    values = np.asarray(degrees, dtype=float)
    weights = np.asarray(counts, dtype=float)
    if len(values) == 0 or np.any(values <= 0) or np.any(weights <= 0):
        raise ValueError("幂律拟合只接受正度数和正频数")
    x_min = float(values[0])
    n_obs = float(np.sum(weights))
    log_sum = float(np.dot(weights, np.log(values)))

    def log_likelihood(alpha):
        zeta = hurwitz_zeta(alpha, x_min)
        return -n_obs * math.log(zeta) - alpha * log_sum

    return _maximize_golden(log_likelihood, lower, upper)


def discrete_power_law_ks(degrees, counts, alpha, x_min):
    """离散幂律 KS：比较经验生存函数与理论生存函数的差值。"""
    values = np.asarray(degrees, dtype=float)
    weights = np.asarray(counts, dtype=float)
    total = float(np.sum(weights))
    zeta_min = hurwitz_zeta(alpha, float(x_min))
    cumulative = np.cumsum(weights)
    empirical = (total - cumulative) / total
    theoretical = hurwitz_zeta(alpha, values + 1.0) / zeta_min
    return float(np.max(np.abs(empirical - theoretical)))


def fit_power_law_discrete(degree_counts, min_tail_nodes=50):
    """扫描 x_min 并返回离散幂律拟合结果。"""
    combined = {}
    for degree, count in degree_counts:
        degree = int(degree)
        count = int(count)
        if degree > 0 and count > 0:
            combined[degree] = combined.get(degree, 0) + count
    if not combined:
        raise ValueError("没有可用于幂律拟合的正度数节点")

    degrees = np.array(sorted(combined), dtype=int)
    counts = np.array([combined[int(degree)] for degree in degrees], dtype=float)
    positive_nodes = int(np.sum(counts))
    suffix_nodes = np.cumsum(counts[::-1])[::-1]
    best = None
    candidate_count = 0

    for index, x_min in enumerate(degrees):
        tail_nodes = int(suffix_nodes[index])
        if tail_nodes < min_tail_nodes:
            break
        candidate_count += 1
        tail_degrees = degrees[index:]
        tail_counts = counts[index:]
        alpha = estimate_discrete_alpha(tail_degrees, tail_counts)
        ks = discrete_power_law_ks(tail_degrees, tail_counts, alpha, int(x_min))
        candidate = {
            "alpha": alpha,
            "x_min": int(x_min),
            "ks": ks,
            "tail_nodes": tail_nodes,
            "tail_ratio": round(tail_nodes / positive_nodes, 6),
        }
        if best is None or (ks, x_min) < (best["ks"], best["x_min"]):
            best = candidate

    if best is None:
        raise ValueError("正度数节点数少于幂律拟合最小尾部要求")
    best.update({
        "alpha": round(best["alpha"], 6),
        "ks": round(best["ks"], 6),
        "candidate_xmin_count": candidate_count,
        "min_tail_nodes": min_tail_nodes,
        "positive_nodes": positive_nodes,
        "method": "discrete_mle_with_ks_xmin_selection",
    })
    return best


def weighted_quantile(pdf, count_col, probabilities):
    """从“度数 -> 节点数”表计算稳定的 lower 分位数。"""
    ordered = pdf.sort_values("degree")
    total = int(ordered[count_col].sum())
    cumulative = ordered[count_col].cumsum()
    result = []
    for probability in probabilities:
        target = probability * total
        index = cumulative[cumulative >= target].index[0]
        result.append(float(ordered.loc[index, "degree"]))
    return result


def degree_distribution_asymmetry(in_pdf, out_pdf, n_nodes, max_in, max_out):
    """比较入度与出度分布，返回可复现的分布差异指标。"""
    max_degree = max(int(max_in), int(max_out))
    in_counts = np.zeros(max_degree + 1, dtype=float)
    out_counts = np.zeros(max_degree + 1, dtype=float)
    for row in in_pdf.itertuples(index=False):
        in_counts[int(row.degree)] += float(row.node_count)
    for row in out_pdf.itertuples(index=False):
        out_counts[int(row.degree)] += float(row.node_count)

    in_prob = in_counts / float(n_nodes)
    out_prob = out_counts / float(n_nodes)
    cdf_in = np.cumsum(in_prob)
    cdf_out = np.cumsum(out_prob)
    ks = float(np.max(np.abs(cdf_in - cdf_out)))
    total_variation = float(0.5 * np.sum(np.abs(in_prob - out_prob)))
    max_ratio = round(float(max_out) / float(max_in), 6) if max_in else None

    in_q = weighted_quantile(in_pdf, "node_count", [0.5, 0.9, 0.99, 0.999])
    out_q = weighted_quantile(out_pdf, "node_count", [0.5, 0.9, 0.99, 0.999])
    p99_ratio = (
        round(out_q[2] / in_q[2], 6) if in_q[2] else None
    )
    conclusion = (
        "入度与出度分布不完全对称：最大出度为最大入度的 %.3f 倍，"
        "P99 出度/入度比为 %.3f，经验分布 KS 距离为 %.6f。"
        % (max_ratio, p99_ratio, ks)
    )
    return {
        "identical_distribution": bool(np.array_equal(in_counts, out_counts)),
        "ks_distance": round(ks, 6),
        "total_variation_distance": round(total_variation, 6),
        "max_out_over_max_in": max_ratio,
        "p99_out_over_in": p99_ratio,
        "conclusion": conclusion,
    }


def empirical_ccdf(pdf):
    """按全部正度节点归一化的经验 CCDF：P(K >= k | K > 0)。"""
    ordered = pdf[pdf["degree"] > 0].sort_values("degree")
    degrees = ordered["degree"].to_numpy(dtype=float)
    counts = ordered["node_count"].to_numpy(dtype=float)
    survival = np.cumsum(counts[::-1])[::-1] / np.sum(counts)
    return degrees, survival


def fitted_ccdf(pdf, fit, maximum):
    """返回与经验 CCDF 使用同一全量正度节点分母的理论拟合线。"""
    degrees, survival = empirical_ccdf(pdf)
    start = max(1, int(fit["x_min"]))
    if maximum < start:
        return np.array([]), np.array([])
    positions = np.searchsorted(degrees, start)
    if positions >= len(degrees) or int(degrees[positions]) != start:
        raise ValueError("拟合 x_min=%d 不是观测到的正度数" % start)
    tail_probability = float(survival[positions])
    points = np.unique(np.round(np.geomspace(start, maximum, 120)).astype(int))
    theoretical = (
        tail_probability
        * hurwitz_zeta(fit["alpha"], points.astype(float))
        / hurwitz_zeta(fit["alpha"], float(fit["x_min"]))
    )
    return points, theoretical


def plot_livejournal_ccdf(in_pdf, out_pdf, out_fit, in_fit):
    """绘制 LiveJournal 入度/出度 CCDF 与离散幂律拟合线。"""
    ps.setup()
    import matplotlib.pyplot as plt

    in_degrees, in_survival = empirical_ccdf(in_pdf)
    out_degrees, out_survival = empirical_ccdf(out_pdf)
    max_degree = int(max(in_degrees.max(), out_degrees.max()))
    out_x, out_y = fitted_ccdf(out_pdf, out_fit, max_degree)
    in_x, in_y = fitted_ccdf(in_pdf, in_fit, max_degree)

    fig, ax = plt.subplots()
    ax.plot(out_degrees, out_survival, linewidth=1.8, color=ps.COLORS[0],
            label="出度观测")
    ax.plot(in_degrees, in_survival, linewidth=1.8, color=ps.COLORS[1],
            label="入度观测")
    ax.plot(out_x, out_y, linestyle="--", linewidth=1.4, color=ps.COLORS[0],
            label="出度拟合 α=%.3f, x_min=%d" % (
                out_fit["alpha"], out_fit["x_min"]))
    ax.plot(in_x, in_y, linestyle="--", linewidth=1.4, color=ps.COLORS[1],
            label="入度拟合 α=%.3f, x_min=%d" % (
                in_fit["alpha"], in_fit["x_min"]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("度 k")
    ax.set_ylabel("P(K ≥ k)")
    ax.set_title("LiveJournal 入度与出度 CCDF（全量）")
    ax.legend()
    return ps.savefig(fig, "livejournal_degree_dist.png")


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
    vertices = load_vertices(spark, tag).cache()
    n_edges = edges.count()
    n_nodes = vertices.count()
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
            "power_law_alpha": None,
            "power_law_ks": None,
        }
        save_json(summary, "%s_degree_summary" % tag)
        ps.loglog_scatter(
            dist["degree"], dist["node_count"],
            xlabel="无向度 k", ylabel="度数为 k 的节点数 P(k)",
            title="Facebook 无向度分布（双对数）",
            name="%s_degree_dist.png" % tag,
        )
        summary_label = "平均无向度 %.3f，最大无向度 %d" % (avg_degree, max_degree)
    else:
        out_counts = (
            edges.groupBy(F.col("src").alias("node_id"))
            .agg(F.count("*").alias("out_degree"))
        )
        in_counts = (
            edges.groupBy(F.col("dst").alias("node_id"))
            .agg(F.count("*").alias("in_degree"))
        )
        degree_table = (
            vertices.select(F.col("id").alias("node_id"))
            .join(out_counts, "node_id", "left")
            .join(in_counts, "node_id", "left")
            .fillna(0, subset=["out_degree", "in_degree"])
            .cache()
        )
        degree_totals = degree_table.agg(
            F.sum("out_degree").alias("sum_out"),
            F.sum("in_degree").alias("sum_in"),
        ).collect()[0]
        if int(degree_totals["sum_out"]) != n_edges:
            raise RuntimeError("出度总和与边数不一致")
        if int(degree_totals["sum_in"]) != n_edges:
            raise RuntimeError("入度总和与边数不一致")

        out_pdf = (
            degree_table.groupBy("out_degree").count()
            .withColumnRenamed("out_degree", "degree")
            .withColumnRenamed("count", "node_count")
            .orderBy("degree")
            .toPandas()
        )
        in_pdf = (
            degree_table.groupBy("in_degree").count()
            .withColumnRenamed("in_degree", "degree")
            .withColumnRenamed("count", "node_count")
            .orderBy("degree")
            .toPandas()
        )
        if int(out_pdf["node_count"].sum()) != n_nodes:
            raise RuntimeError("出度分布的节点总数不完整")
        if int(in_pdf["node_count"].sum()) != n_nodes:
            raise RuntimeError("入度分布的节点总数不完整")

        for direction, pdf in (("out", out_pdf), ("in", in_pdf)):
            exported = pdf.copy()
            exported.insert(0, "dataset", tag)
            exported.insert(1, "direction", direction)
            save_csv(exported, "%s_degree_dist_%s" % (tag, direction))

        head_ratio = 0.001
        head_node_count = max(1, int(round(n_nodes * head_ratio)))
        out_top = (
            degree_table.select("node_id", "out_degree", "in_degree")
            .orderBy(F.desc("out_degree"), F.asc("node_id"))
            .limit(head_node_count)
            .toPandas()
        )
        in_top = (
            degree_table.select("node_id", "out_degree", "in_degree")
            .orderBy(F.desc("in_degree"), F.asc("node_id"))
            .limit(head_node_count)
            .toPandas()
        )

        def head_stats(top_pdf, degree_column):
            head_edges = int(top_pdf[degree_column].sum())
            return {
                "head_ratio": head_ratio,
                "head_node_count": int(len(top_pdf)),
                "head_edges": head_edges,
                "head_edge_share": round(
                    head_edges / float(n_edges), 6
                ) if n_edges else 0.0,
                "share_method": "exact_top_k",
                "tie_breaker": "degree_desc_then_node_id_asc",
                "cutoff_degree": int(top_pdf[degree_column].iloc[-1]),
            }

        out_head = head_stats(out_top, "out_degree")
        in_head = head_stats(in_top, "in_degree")
        out_top20 = out_top.head(args.topk).copy()
        in_top20 = in_top.head(args.topk).copy()
        out_top20.insert(0, "rank", range(1, len(out_top20) + 1))
        out_top20.insert(0, "dataset", tag)
        out_top20 = out_top20[
            ["dataset", "rank", "node_id", "out_degree", "in_degree"]
        ]
        save_csv(out_top20, "%s_top%d" % (tag, args.topk))

        out_top_nodes = set(int(value) for value in out_top20["node_id"])
        in_top_nodes = set(int(value) for value in in_top20["node_id"])
        overlap_nodes = sorted(out_top_nodes & in_top_nodes)

        qs_in = weighted_quantile(in_pdf, "node_count", [0.5, 0.9, 0.99, 0.999])
        qs_out = weighted_quantile(out_pdf, "node_count", [0.5, 0.9, 0.99, 0.999])
        max_out = int(out_top["out_degree"].iloc[0])
        max_in = int(in_top["in_degree"].iloc[0])
        avg_degree = round(n_edges / n_nodes, 3) if n_nodes else None

        power_out = fit_power_law_discrete(
            zip(out_pdf["degree"], out_pdf["node_count"])
        )
        power_in = fit_power_law_discrete(
            zip(in_pdf["degree"], in_pdf["node_count"])
        )
        asymmetry = degree_distribution_asymmetry(
            in_pdf, out_pdf, n_nodes, max_in, max_out
        )

        summary = {
            "dataset": tag,
            "tag": tag,
            "graph_type": "directed",
            "scope": "full",
            "sample_frac": 1.0,
            "edges": n_edges,
            "nodes": n_nodes,
            "avg_in_degree": avg_degree,
            "avg_out_degree": avg_degree,
            "max_in_degree": max_in,
            "max_out_degree": max_out,
            "in_degree_quantiles": {
                "p50": qs_in[0], "p90": qs_in[1],
                "p99": qs_in[2], "p999": qs_in[3],
            },
            "out_degree_quantiles": {
                "p50": qs_out[0], "p90": qs_out[1],
                "p99": qs_out[2], "p999": qs_out[3],
            },
            "head_ratio": head_ratio,
            "head_direction": "out",
            "head_node_count": out_head["head_node_count"],
            "head_edges": out_head["head_edges"],
            "head_edge_share": out_head["head_edge_share"],
            "share_method": out_head["share_method"],
            "tie_breaker": out_head["tie_breaker"],
            "out_degree_head": out_head,
            "in_degree_head": in_head,
            "power_law_alpha": power_out["alpha"],
            "power_law_xmin": power_out["x_min"],
            "power_law_ks": power_out["ks"],
            "power_law_method": power_out["method"],
            "power_law_out": power_out,
            "power_law_in": power_in,
            "top20_overlap_count": len(overlap_nodes),
            "top20_overlap_nodes": overlap_nodes,
            "out_top20": [
                {
                    "node_id": int(row.node_id),
                    "out_degree": int(row.out_degree),
                    "in_degree": int(row.in_degree),
                }
                for row in out_top20.itertuples(index=False)
            ],
            "in_top20": [
                {
                    "node_id": int(row.node_id),
                    "out_degree": int(row.out_degree),
                    "in_degree": int(row.in_degree),
                }
                for row in in_top20.itertuples(index=False)
            ],
            "in_out_asymmetry": asymmetry,
        }
        save_json(summary, "%s_degree_summary" % tag)
        plot_livejournal_ccdf(in_pdf, out_pdf, power_out, power_in)
        summary_label = "平均出度 %.3f，最大出度 %d，最大入度 %d" % (
            summary["avg_out_degree"], max_out, max_in
        )

    print("\n===== 度分布结论 =====")
    print("  " + summary_label)
    if dataset == "facebook":
        print("  中位数 %s，p99 %s" % (qs[0], qs[2]))
    else:
        print("  入度中位数 %.0f / p99 %.0f；出度中位数 %.0f / p99 %.0f"
              % (qs_in[0], qs_in[2], qs_out[0], qs_out[2]))
        print("  出度幂律：alpha=%.6f，x_min=%d，KS=%.6f"
              % (power_out["alpha"], power_out["x_min"], power_out["ks"]))
        print("  入度/出度分布：%s" % asymmetry["conclusion"])
    print("  总耗时 %.1f 秒" % (time.perf_counter() - t0))

    spark.stop()


if __name__ == "__main__":
    main()
