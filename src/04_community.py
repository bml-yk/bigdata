# -*- coding: utf-8 -*-
"""
04_community.py —— 社区检测、覆盖度和稳定性验证。

两个任务互相独立：

    --task circles  （默认，快）
        1. 在 10 个 ego-Facebook 网络上运行 Louvain，并与人工圈子计算 NMI；
        2. 在 facebook_combined 全量无向图上运行 10 个随机种子的 Louvain；
        3. 输出最大社区占比、平均社区大小、单节点社区比例和两两 NMI。

    --task lpa      （慢，跑 Spark 大图）
        在 LiveJournal 抽样图上运行 GraphFrames LPA。GraphFrames LPA 不支持
        随机种子，因此多次运行只能称为“固定初始化的确定性复现验证”，不能
        称为随机稳定性实验。

跑法：
    .venv\\Scripts\\python.exe src\\04_community.py --task circles
    .venv\\Scripts\\python.exe src\\04_community.py --task lpa ^
        --dataset livejournal_e1 --max-iter 10 --repeat 5
"""
import argparse
import gzip
import itertools
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import PARQUET, PROJECT_ROOT, RAW, load_edges, load_vertices, save_csv, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

FACEBOOK_DIR = RAW / "facebook" / "facebook"
if not (FACEBOOK_DIR / "0.edges").is_file() and (RAW / "facebook" / "0.edges").is_file():
    FACEBOOK_DIR = RAW / "facebook"
FACEBOOK_COMBINED_GZ = RAW / "facebook_combined.txt.gz"
FACEBOOK_COMBINED_TXT = RAW / "facebook_combined.txt"
EGOS = [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]
LOUVAIN_SEEDS = list(range(1, 11))
LPA_REQUIRED_REPEAT = 5
LPA_GRAPH_TYPE = "undirected_projection"
LPA_EDGE_PROCESSING = "canonical_unordered_pairs_self_loops_removed_deduplicated"


def nmi(a, b):
    """归一化互信息；标签编号本身不影响结果。"""
    n = len(a)
    if n == 0:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    cab = Counter(zip(a, b))

    def entropy(counter):
        return -sum((count / n) * math.log(count / n) for count in counter.values())

    ha, hb = entropy(ca), entropy(cb)
    if ha == 0 or hb == 0:
        return 1.0 if ha == hb else 0.0

    mutual_information = 0.0
    for (x, y), count in cab.items():
        pxy = count / n
        px = ca[x] / n
        py = cb[y] / n
        mutual_information += pxy * math.log(pxy / (px * py))
    return mutual_information / math.sqrt(ha * hb)


def pairwise_nmi_summary(label_series_list, node_ids=None):
    """对多组按节点对齐的标签计算两两 NMI。"""
    if len(label_series_list) < 2:
        return {
            "available": False,
            "pairs": 0,
            "min": None,
            "mean": None,
            "max": None,
        }, []

    aligned = []
    if node_ids is None:
        node_ids = label_series_list[0].index.tolist()
    for series in label_series_list:
        aligned.append([int(value) for value in series.loc[node_ids].tolist()])

    pair_rows = []
    values = []
    for (i, labels_a), (j, labels_b) in itertools.combinations(
        enumerate(aligned, start=1), 2
    ):
        score = float(nmi(labels_a, labels_b))
        values.append(score)
        pair_rows.append({
            "run_a": i,
            "run_b": j,
            "nmi": round(score, 6),
        })

    return {
        "available": True,
        "pairs": len(values),
        "min": round(float(np.min(values)), 6),
        "mean": round(float(np.mean(values)), 6),
        "max": round(float(np.max(values)), 6),
    }, pair_rows


def community_size_metrics(sizes, nodes=None):
    """从按社区聚合的 size 列计算覆盖度和碎片化指标。"""
    if isinstance(sizes, pd.DataFrame):
        size_values = sizes["size"].astype(int).tolist()
    else:
        size_values = [int(x) for x in sizes]

    total_nodes = int(nodes if nodes is not None else sum(size_values))
    community_count = len(size_values)
    largest = max(size_values) if size_values else 0
    singleton_count = sum(1 for size in size_values if size == 1)

    return {
        "nodes": total_nodes,
        "communities": community_count,
        "largest_community": largest,
        "largest_community_ratio": round(largest / total_nodes, 6) if total_nodes else 0.0,
        "average_community_size": round(total_nodes / community_count, 6) if community_count else 0.0,
        "singleton_community_count": singleton_count,
        "singleton_community_ratio": round(
            singleton_count / community_count, 6
        ) if community_count else 0.0,
    }


def stability_stats(rows, field):
    values = [float(row[field]) for row in rows]
    return {
        "min": round(float(np.min(values)), 6),
        "mean": round(float(np.mean(values)), 6),
        "max": round(float(np.max(values)), 6),
        "std": round(float(np.std(values)), 6),
    }


def read_edges(path):
    arr = np.loadtxt(path, dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def read_circles(path):
    circles = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            ids = [int(x) for x in line.split() if x.strip().lstrip("-").isdigit()]
            if ids:
                circles.append(set(ids))
    return circles


def read_facebook_combined_graph():
    import networkx as nx

    if FACEBOOK_COMBINED_GZ.exists():
        opener = gzip.open
        path = FACEBOOK_COMBINED_GZ
    elif FACEBOOK_COMBINED_TXT.exists():
        opener = open
        path = FACEBOOK_COMBINED_TXT
    else:
        raise FileNotFoundError(
            "缺少 facebook_combined.txt.gz 或解压后的 facebook_combined.txt"
        )

    graph = nx.Graph()
    with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                graph.add_edge(int(parts[0]), int(parts[1]))
    return graph


def louvain_partition(graph, seed):
    import community as community_louvain

    started = time.perf_counter()
    partition = community_louvain.best_partition(
        graph,
        random_state=seed,
        weight="weight",
    )
    modularity = float(community_louvain.modularity(partition, graph))
    elapsed = time.perf_counter() - started
    return partition, modularity, elapsed


def partition_size_series(partition):
    counts = Counter(partition.values())
    return pd.DataFrame(
        [{"community": cid, "size": size} for cid, size in counts.items()]
    ).sort_values("size", ascending=False).reset_index(drop=True)


def task_circles():
    import networkx as nx

    ego_rows = []
    global_labelled_nodes = set()

    for ego in EGOS:
        edge_path = FACEBOOK_DIR / ("%d.edges" % ego)
        circle_path = FACEBOOK_DIR / ("%d.circles" % ego)
        if not edge_path.exists() or not circle_path.exists():
            print("  跳过 %d（文件缺失）" % ego)
            continue

        edges = read_edges(edge_path)
        graph = nx.Graph()
        graph.add_edges_from(map(tuple, edges))
        circles = read_circles(circle_path)

        # 多归属节点按课件/旧脚本口径，取第一个包含它的人工圈子。
        truth = {}
        for circle_id, circle in enumerate(circles):
            for node in circle:
                if node in graph.nodes and node not in truth:
                    truth[node] = circle_id

        partition, modularity, _ = louvain_partition(graph, 42)
        common_nodes = [node for node in truth if node in partition]
        global_labelled_nodes.update(common_nodes)

        if common_nodes:
            score = nmi(
                [truth[node] for node in common_nodes],
                [partition[node] for node in common_nodes],
            )
        else:
            score = float("nan")

        size_df = partition_size_series(partition)
        metrics = community_size_metrics(size_df, graph.number_of_nodes())
        labelled_ratio = len(common_nodes) / graph.number_of_nodes()

        row = {
            "dataset": "facebook",
            "scope": "full",
            "graph_scope": "ego_network",
            "ego": ego,
            "algorithm": "louvain",
            "seed": 42,
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "circles": len(circles),
            "labelled_nodes": len(common_nodes),
            "labelled_node_ratio": round(labelled_ratio, 6),
            "modularity": round(modularity, 6),
            "nmi": round(score, 6),
            "largest_community": metrics["largest_community"],
            "largest_community_ratio": metrics["largest_community_ratio"],
            "average_community_size": metrics["average_community_size"],
            "singleton_community_ratio": metrics["singleton_community_ratio"],
        }
        ego_rows.append(row)
        print(
            "  ego %-5d 节点 %-5d 圈子 %-3d modularity %.3f NMI %.3f 最大社区 %.2f%%"
            % (
                ego,
                graph.number_of_nodes(),
                len(circles),
                modularity,
                score,
                100 * metrics["largest_community_ratio"],
            )
        )

    if not ego_rows:
        raise FileNotFoundError(
            "未在 %s 找到任何 ego 网络的 .edges/.circles 文件" % FACEBOOK_DIR
        )

    ego_df = pd.DataFrame(ego_rows)
    save_csv(ego_df, "facebook_circles_nmi")

    ego_summary = {
        "ego_count": int(len(ego_df)),
        "mean_nmi": round(float(ego_df["nmi"].mean()), 4),
        "mean_modularity": round(float(ego_df["modularity"].mean()), 4),
        "mean_largest_community_ratio": round(
            float(ego_df["largest_community_ratio"].mean()), 6
        ),
        "mean_average_community_size": round(
            float(ego_df["average_community_size"].mean()), 6
        ),
        "mean_singleton_community_ratio": round(
            float(ego_df["singleton_community_ratio"].mean()), 6
        ),
        "mean_labelled_node_ratio": round(
            float(ego_df["labelled_node_ratio"].mean()), 6
        ),
        "note": "NMI 越低说明纯拓扑方法越难还原多归属人工圈子；ego 均值不是重叠节点去重后的全局值。",
    }
    save_json({
        "dataset": "facebook",
        "scope": "full",
        "graph_type": "undirected",
        "egos": ego_summary["ego_count"],
        "mean_nmi": ego_summary["mean_nmi"],
        "mean_modularity": ego_summary["mean_modularity"],
        "ego_aggregate": ego_summary,
        "note": ego_summary["note"],
    }, "facebook_circles_summary")

    print("  开始 facebook_combined 全量图的 10 个 Louvain 随机种子实验")
    combined_graph = read_facebook_combined_graph()
    combined_nodes = combined_graph.number_of_nodes()
    combined_edges = combined_graph.number_of_edges()
    labelled_union_count = len(global_labelled_nodes)

    stability_rows = []
    label_series = []
    node_order = list(combined_graph.nodes())

    for seed in LOUVAIN_SEEDS:
        partition, modularity, elapsed = louvain_partition(combined_graph, seed)
        size_df = partition_size_series(partition)
        metrics = community_size_metrics(size_df, combined_nodes)
        labels = pd.Series(
            [partition[node] for node in node_order],
            index=node_order,
            name="label",
        )
        label_series.append(labels)

        row = {
            "dataset": "facebook",
            "scope": "full",
            "graph_scope": "facebook_combined",
            "algorithm": "louvain",
            "seed": seed,
            "nodes": combined_nodes,
            "edges": combined_edges,
            "labelled_nodes": labelled_union_count,
            "labelled_node_ratio": round(labelled_union_count / combined_nodes, 6),
            "modularity": round(modularity, 6),
            "elapsed_seconds": round(elapsed, 3),
            **metrics,
        }
        stability_rows.append(row)
        print(
            "  seed %-2d 社区 %-4d modularity %.4f 最大占比 %.4f"
            % (seed, metrics["communities"], modularity,
               metrics["largest_community_ratio"])
        )

    stability_df = pd.DataFrame(stability_rows)
    save_csv(stability_df, "facebook_louvain_stability")

    pairwise_summary, pair_rows = pairwise_nmi_summary(label_series, node_order)
    for row in pair_rows:
        row.update({
            "dataset": "facebook",
            "scope": "full",
            "graph_scope": "facebook_combined",
            "algorithm": "louvain",
            "seed_a": LOUVAIN_SEEDS[int(row["run_a"]) - 1],
            "seed_b": LOUVAIN_SEEDS[int(row["run_b"]) - 1],
        })
    pairwise_df = pd.DataFrame(pair_rows)
    save_csv(pairwise_df, "facebook_stability_pairwise_nmi")

    communities_stats = stability_stats(stability_rows, "communities")
    modularity_stats = stability_stats(stability_rows, "modularity")
    largest_stats = stability_stats(stability_rows, "largest_community_ratio")
    singleton_stats = stability_stats(stability_rows, "singleton_community_ratio")
    average_size_stats = stability_stats(stability_rows, "average_community_size")

    community_summary = {
        "dataset": "facebook",
        "scope": "full",
        "graph_type": "undirected",
        "graph_scope": "facebook_combined",
        "graph_source": "facebook_combined.txt.gz",
        "nodes": combined_nodes,
        "edges": combined_edges,
        "labelled_nodes": labelled_union_count,
        "labelled_node_ratio": round(labelled_union_count / combined_nodes, 6),
        "circles": {
            "ego_count": ego_summary["ego_count"],
            "mean_nmi": ego_summary["mean_nmi"],
            "mean_modularity": ego_summary["mean_modularity"],
            "nmi_csv": "results/facebook_circles_nmi.csv",
        },
        "ego_aggregate": ego_summary,
        "louvain": {
            "stability_type": "random_seed",
            "random_seed_supported": True,
            "seed_start": LOUVAIN_SEEDS[0],
            "seed_end": LOUVAIN_SEEDS[-1],
            "seed_count": len(LOUVAIN_SEEDS),
            "communities": communities_stats,
            "modularity": modularity_stats,
            "largest_community_ratio": largest_stats,
            "average_community_size": average_size_stats,
            "singleton_community_ratio": singleton_stats,
            "pairwise_nmi": pairwise_summary,
            "stability_csv": "results/facebook_louvain_stability.csv",
            "pairwise_nmi_csv": "results/facebook_stability_pairwise_nmi.csv",
        },
        "largest_community": int(stability_rows[0]["largest_community"]),
        "largest_community_ratio": largest_stats["mean"],
        "average_community_size": average_size_stats["mean"],
        "singleton_community_ratio": singleton_stats["mean"],
        "note": (
            "Louvain 10 个随机种子用于真实随机稳定性；ego NMI 用于评价人工圈子还原度。"
            "人工圈子存在多归属，当前按首个包含节点的圈子进行单标签评价。"
        ),
    }
    save_json(community_summary, "facebook_community_summary")
    plot_facebook_stability(stability_df, pairwise_df)

    print("\n===== Facebook 社区检测结论 =====")
    print(
        "  全量图 %d 节点；Louvain 最大社区平均占比 %.4f，两两 NMI 均值 %.4f"
        % (
            combined_nodes,
            largest_stats["mean"],
            pairwise_summary["mean"],
        )
    )
    print(
        "  10 个 ego 网络平均 NMI %.4f、平均 modularity %.4f"
        % (ego_summary["mean_nmi"], ego_summary["mean_modularity"])
    )


def plot_facebook_stability(stability_df, pairwise_df):
    ps.setup()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax0 = axes[0]
    ax0.plot(
        stability_df["seed"],
        stability_df["modularity"],
        marker="o",
        color=ps.COLORS[0],
        label="模块度",
    )
    ax0.plot(
        stability_df["seed"],
        stability_df["largest_community_ratio"],
        marker="s",
        color=ps.COLORS[1],
        label="最大社区占比",
    )
    ax0.set_xlabel("Louvain 随机种子")
    ax0.set_ylabel("指标值")
    ax0.set_title("多种子社区指标波动")
    ax0.set_xticks(LOUVAIN_SEEDS)
    ax0.legend()

    ax1 = axes[1]
    matrix = np.eye(len(LOUVAIN_SEEDS))
    seed_index = {seed: i for i, seed in enumerate(LOUVAIN_SEEDS)}
    for _, row in pairwise_df.iterrows():
        i = seed_index[int(row["seed_a"])] if "seed_a" in row else int(row["run_a"]) - 1
        j = seed_index[int(row["seed_b"])] if "seed_b" in row else int(row["run_b"]) - 1
        matrix[i, j] = float(row["nmi"])
        matrix[j, i] = float(row["nmi"])
    # 本实验 NMI 集中在较高区间；固定色阶并标注数值，避免所有格子颜色几乎相同。
    image = ax1.imshow(matrix, vmin=0.96, vmax=1.0, cmap="Blues")
    ax1.set_xticks(range(len(LOUVAIN_SEEDS)))
    ax1.set_yticks(range(len(LOUVAIN_SEEDS)))
    ax1.set_xticklabels(LOUVAIN_SEEDS)
    ax1.set_yticklabels(LOUVAIN_SEEDS)
    ax1.set_xlabel("随机种子")
    ax1.set_ylabel("随机种子")
    ax1.set_title("两两划分 NMI（色阶 0.96—1.00）")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax1.text(
                j,
                i,
                "%.3f" % value,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value >= 0.985 else "#1f2d3d",
            )
    fig.colorbar(image, ax=ax1, fraction=0.046, pad=0.04)

    fig.tight_layout()
    ps.savefig(fig, "facebook_community_stability.png")


def run_lpa_once(tag, max_iter, driver_memory, partitions):
    """运行一次 GraphFrames LPA，返回规模表、标签表、节点/边数和耗时。"""
    from spark_session import get_spark
    from graphframes import GraphFrame

    started = time.perf_counter()
    spark = get_spark(
        "04_lpa_" + tag,
        driver_memory=driver_memory,
        shuffle_partitions=partitions,
    )
    vertices = load_vertices(spark, tag).cache()
    # 必须显式构建无向简单投影：删除自环，把端点规范为无序对后去重；
    # GraphX 会沿每条规范边向两端发消息，互惠边不会再重复计权。
    # localCheckpoint 截断规范化/dropDuplicates 血缘，避免 GraphX 每轮重算时保留较大的 shuffle 血缘。
    edges = load_edges(spark, tag, undirected=True).localCheckpoint()
    n_edges = edges.count()

    graph = GraphFrame(vertices, edges)
    algorithm_started = time.perf_counter()
    labels_spark = graph.labelPropagation(maxIter=max_iter).cache()
    n_nodes = labels_spark.count()
    print("[%.1fs] 标签传播完成，节点 %d" % (time.perf_counter() - algorithm_started, n_nodes))

    sizes = (
        labels_spark.groupBy("label")
        .count()
        .withColumnRenamed("count", "size")
        .orderBy("size", ascending=False)
    )
    size_pdf = sizes.toPandas()
    size_pdf.insert(0, "dataset", tag)

    label_pdf = labels_spark.select("id", "label").toPandas()
    elapsed = time.perf_counter() - started
    spark.stop()
    return size_pdf, label_pdf, n_nodes, n_edges, elapsed


def save_lpa_assignments(tag, labels_pdf):
    """把第一次 LPA 的节点级归属写入分析层 Parquet（B 任务契约 5.1）。

    必须在同一进程、同一次运行中保存，保证节点归属与本次 summary 的
    社区数、最大社区严格同源；目录位于被 .gitignore 忽略的 data/parquet/。
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    ordered = (
        labels_pdf[["id", "label"]]
        .drop_duplicates("id")
        .assign(
            node_id=lambda frame: frame["id"].astype("int64"),
            group_id=lambda frame: "lpa_" + frame["label"].astype("int64").astype(str),
        )
        .sort_values("node_id")[["node_id", "group_id"]]
        .reset_index(drop=True)
    )
    table = pa.table(
        {
            "node_id": pa.array(ordered["node_id"].tolist(), type=pa.int64()),
            "group_id": pa.array(ordered["group_id"].tolist(), type=pa.string()),
        },
        schema=pa.schema([
            pa.field("node_id", pa.int64(), nullable=False),
            pa.field("group_id", pa.string(), nullable=False),
        ]),
    )
    directory = PARQUET / tag / "ads" / "community_assignments" / "algorithm=lpa"
    if directory.exists():
        import shutil

        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "part-00000.parquet"
    pq.write_table(table, str(path))
    print("  已写出 %s（%d 行）" % (path.relative_to(PROJECT_ROOT).as_posix(), table.num_rows))
    return path


def plot_community_sizes(pdf, tag):
    """社区规模分布图：横轴社区排名（log），纵轴社区大小（log）。"""
    ps.setup()
    import matplotlib.pyplot as plt

    sizes = pdf["size"].sort_values(ascending=False)
    fig, ax = plt.subplots()
    ax.plot(
        range(1, len(sizes) + 1),
        sizes,
        marker="o",
        markersize=3,
        linewidth=0,
        alpha=0.7,
        color=ps.COLORS[0],
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("社区排名（按大小）")
    ax.set_ylabel("社区大小（节点数）")
    ax.set_title("LPA 社区规模分布（%s）" % tag)
    ps.savefig(fig, "%s_community_sizes.png" % tag)


def task_lpa(tag, max_iter, driver_memory, partitions, repeat=LPA_REQUIRED_REPEAT):
    # GraphFrames labelPropagation 没有随机种子参数，初始标签固定为顶点 id。
    # 多次运行只能验证确定性复现，不能表述为随机稳定性。
    if repeat != LPA_REQUIRED_REPEAT:
        raise ValueError(
            "Issue #4 社区稳定性验收要求 repeat=%d，当前为 %d"
            % (LPA_REQUIRED_REPEAT, repeat)
        )

    run_rows = []
    label_series = []
    node_order = None
    last_sizes = None
    n_nodes = 0
    n_edges = 0

    for run_no in range(1, repeat + 1):
        print("===== LPA 第 %d/%d 次确定性复现（无向简单投影） =====" % (run_no, repeat))
        sizes, labels, n_nodes, n_edges, elapsed = run_lpa_once(
            tag, max_iter, driver_memory, partitions
        )
        last_sizes = sizes
        if run_no == 1:
            save_lpa_assignments(tag, labels)
        save_csv(sizes, "%s_lpa_communities" % tag)
        plot_community_sizes(sizes, tag)

        metrics = community_size_metrics(sizes, n_nodes)
        if node_order is None:
            node_order = labels["id"].astype(int).tolist()
        label_series.append(
            labels.drop_duplicates("id")
            .set_index("id")["label"]
            .astype(int)
        )

        run_rows.append({
            "run": run_no,
            "dataset": tag,
            "scope": "1%" if "_e1" in tag else ("10%" if "_e10" in tag else "full"),
            "algorithm": "graphframes_lpa",
            "graph_type": LPA_GRAPH_TYPE,
            "edge_processing": LPA_EDGE_PROCESSING,
            "stability_type": "deterministic_repeat",
            "seed": "not_supported",
            "max_iter": max_iter,
            "nodes": n_nodes,
            "edges": n_edges,
            "communities": metrics["communities"],
            "largest_community": metrics["largest_community"],
            "largest_ratio": metrics["largest_community_ratio"],
            "average_community_size": metrics["average_community_size"],
            "singleton_community_ratio": metrics["singleton_community_ratio"],
            "elapsed_seconds": round(elapsed, 1),
        })
        print(
            "  无向边 %d，社区数 %d，最大社区占比 %.4f，单节点社区占比 %.4f，耗时 %.1f 秒"
            % (
                n_edges,
                metrics["communities"],
                metrics["largest_community_ratio"],
                metrics["singleton_community_ratio"],
                elapsed,
            )
        )

    pairwise_summary, pair_rows = pairwise_nmi_summary(label_series, node_order)
    for row in pair_rows:
        row.update({
            "dataset": tag,
            "scope": "1%" if "_e1" in tag else ("10%" if "_e10" in tag else "full"),
            "algorithm": "graphframes_lpa",
            "graph_type": LPA_GRAPH_TYPE,
            "stability_type": "deterministic_repeat",
        })

    if repeat > 1:
        for row in run_rows:
            if row["run"] == 1:
                row["nmi_to_first_run"] = 1.0
            else:
                match = next(
                    item for item in pair_rows
                    if (item["run_a"] == 1 and item["run_b"] == row["run"])
                    or (item["run_b"] == 1 and item["run_a"] == row["run"])
                )
                row["nmi_to_first_run"] = match["nmi"]

        stability_df = pd.DataFrame(run_rows)
        save_csv(stability_df, "%s_lpa_stability" % tag)

        pairwise_df = pd.DataFrame(pair_rows)
        save_csv(pairwise_df, "%s_lpa_pairwise_nmi" % tag)

    communities_stats = stability_stats(run_rows, "communities")
    largest_stats = stability_stats(run_rows, "largest_ratio")
    singleton_stats = stability_stats(run_rows, "singleton_community_ratio")
    average_stats = stability_stats(run_rows, "average_community_size")

    diagnostics = {
        "dataset": tag,
        "scope": "1%" if "_e1" in tag else ("10%" if "_e10" in tag else "full"),
        "sample_frac": 0.01 if "_e1" in tag else (0.1 if "_e10" in tag else 1.0),
        "algorithm": "graphframes_label_propagation",
        "graph_type": LPA_GRAPH_TYPE,
        "edge_processing": LPA_EDGE_PROCESSING,
        "unordered_endpoint_pairs_canonicalized": True,
        "reciprocal_edges_collapsed": True,
        "self_loops_removed": True,
        "stability_type": "deterministic_repeat",
        "random_seed_supported": False,
        "random_stability_claimed": False,
        "max_iter": max_iter,
        "shuffle_partitions": partitions,
        "repeat": repeat,
        "nodes": n_nodes,
        "edges": n_edges,
        "communities": communities_stats,
        "largest_community_ratio": largest_stats,
        "average_community_size": average_stats,
        "singleton_community_ratio": singleton_stats,
        "pairwise_nmi": pairwise_summary,
        "vertex_labels_saved": True,
        "label_persistence_note": (
            "第一次运行的逐节点归属已写入 data/parquet/%s/ads/community_assignments/"
            "algorithm=lpa/（分析层 Parquet，已被 .gitignore 忽略），与本次 summary 同源；"
            "社区规模 CSV 仍用于汇总展示。" % tag
        ),
        "interpretation": (
            "GraphFrames LPA 无随机种子且初始标签固定；同一 Spark 配置"
            "（shuffle_partitions=%d、maxIter=%d）下多次运行结果一致属于确定性复现。"
            "改变 shuffle 分区数或执行环境会改变社区数（实测 400 分区得到 535,445 个社区，"
            "64 分区得到 535,279 个社区），不能宣称为跨配置稳定或随机稳定性。"
            % (partitions, max_iter)
        ),
    }
    save_json(diagnostics, "%s_lpa_diagnostics" % tag)

    first = run_rows[0]
    summary = {
        "dataset": tag,
        "scope": diagnostics["scope"],
        "sample_frac": diagnostics["sample_frac"],
        "graph_type": LPA_GRAPH_TYPE,
        "edge_processing": diagnostics["edge_processing"],
        "unordered_endpoint_pairs_canonicalized": True,
        "reciprocal_edges_collapsed": True,
        "self_loops_removed": True,
        "edges": n_edges,
        "max_iter": max_iter,
        "shuffle_partitions": partitions,
        "repeat": repeat,
        "seed": "not_supported（GraphFrames LPA 无随机种子参数）",
        "random_seed_supported": False,
        "stability_type": "deterministic_repeat",
        "nodes": n_nodes,
        "communities": first["communities"],
        "communities_min": int(communities_stats["min"]),
        "communities_max": int(communities_stats["max"]),
        "communities_std": communities_stats["std"],
        "largest_community": first["largest_community"],
        "largest_ratio": first["largest_ratio"],
        "largest_ratio_min": largest_stats["min"],
        "largest_ratio_max": largest_stats["max"],
        "average_community_size": first["average_community_size"],
        "singleton_community_ratio": first["singleton_community_ratio"],
        "pairwise_nmi": pairwise_summary,
        "vertex_labels_saved": True,
        "covered_nodes": n_nodes,
        "coverage": 1.0,
        "assignment_path": "data/parquet/%s/ads/community_assignments/algorithm=lpa" % tag,
        "diagnostics_json": "results/%s_lpa_diagnostics.json" % tag,
        "note": (
            "LPA 输入已删除自环、规范为无序端点对并去重，是无向简单投影；"
            "GraphFrames LPA 固定初始标签，多次一致是在同一 Spark 配置"
            "（shuffle_partitions=%d）下的确定性复现，改变分区数会得到不同社区数，"
            "不能写成跨配置稳定或随机稳定性；高单节点社区比例说明结果高度碎片化。"
            % partitions
        ),
    }
    save_json(summary, "%s_lpa_summary" % tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["circles", "lpa"], default="circles")
    ap.add_argument("--dataset", default="livejournal")
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument(
        "--partitions",
        type=int,
        default=64,
        help="Spark shuffle 分区数；官方 LPA 口径为 64，改变分区数会改变 LPA 社区数",
    )
    ap.add_argument(
        "--repeat",
        type=int,
        default=LPA_REQUIRED_REPEAT,
        help="LPA 确定性复现次数；Issue #4 验收要求为 5",
    )
    args = ap.parse_args()

    if args.task == "circles":
        task_circles()
    else:
        task_lpa(
            args.dataset,
            args.max_iter,
            args.driver_memory,
            args.partitions,
            repeat=args.repeat,
        )


if __name__ == "__main__":
    main()
