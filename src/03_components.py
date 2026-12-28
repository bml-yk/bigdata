# -*- coding: utf-8 -*-
"""
03_components.py —— 连通性、强/弱连通对比与 k-core。

技术路线：
    弱连通  -> Spark GraphFrames，面向大规模边表；
    强连通  -> NetworkX，仅用于可放入内存的抽样有向图；
    k-core  -> NetworkX，对无向投影做标准核分解。

口径：
    - Facebook 是好友关系无向图，不计算强连通；
    - LiveJournal 是有向关注图，强连通只在抽样图上计算；
    - k-core 明确使用无向投影。

跑法：
    .venv\\Scripts\\python.exe src\\03_components.py --dataset facebook
    .venv\\Scripts\\python.exe src\\03_components.py --dataset livejournal_e1 --driver-memory 1g --partitions 16
    .venv\\Scripts\\python.exe src\\03_components.py --dataset livejournal --skip-strong --skip-kcore --driver-memory 4g --partitions 200

产出：
    results/<tag>_components_sizes.csv
    results/<tag>_components_summary.json
    results/<tag>_kcore_sizes.csv            （可计算时）
    figures/<tag>_components.png
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import get_spark  # noqa: E402
from common import RESULTS, load_edges, load_vertices, save_csv, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402
from graphframes import GraphFrame  # noqa: E402

# 超过这个边数就不把整张有向图放进 NetworkX。
NETWORKX_EDGE_LIMIT = 3_000_000
UNDIRECTED_DATASETS = {"facebook"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="facebook", help="parquet tag，如 facebook / livejournal_e1 / livejournal")
    parser.add_argument("--master", default="local[*]", help="Spark master，例如 local[4]")
    parser.add_argument("--driver-memory", default="4g")
    parser.add_argument("--partitions", type=int, default=64)
    parser.add_argument("--force-scc", action="store_true",
                        help="强制在无向数据集上算强连通，仅用于代码验证")
    parser.add_argument("--skip-strong", action="store_true",
                        help="跳过强连通；LiveJournal 全量弱连通时建议启用")
    parser.add_argument("--skip-kcore", action="store_true",
                        help="跳过 k-core；全量 LiveJournal 建议启用")
    return parser.parse_args()


def base_dataset(tag):
    return tag.split("_", 1)[0]


def scope_info(tag):
    """从 01_load 的 summary 读取抽样信息，保证结果文件能追溯口径。"""
    base = base_dataset(tag)
    summary_path = RESULTS / ("%s_summary.json" % tag)
    fraction = 1.0
    mode = None
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        fraction = float(payload.get("sample_frac") or 1.0)
        mode = payload.get("sample_mode")
    scope = "full" if fraction >= 1.0 else "sample"
    return {
        "dataset": base,
        "tag": tag,
        "scope": scope,
        "sample_frac": fraction,
        "sample_mode": mode,
    }


def weak_components(spark, edges, vertices, n_edges):
    """Spark GraphFrames 弱连通。GraphFrames 的 connectedComponents 忽略方向。"""
    graph = GraphFrame(vertices, edges.select("src", "dst"))
    components = graph.connectedComponents().cache()
    n_nodes = components.count()

    sizes = (
        components.groupBy("component")
        .count()
        .withColumnRenamed("count", "size")
        .orderBy(F.desc("size"), F.asc("component"))
    )
    pdf = sizes.toPandas()
    component_sum = int(pdf["size"].sum()) if len(pdf) else 0
    biggest = int(pdf["size"].iloc[0]) if len(pdf) else 0

    stats = {
        "kind": "weak",
        "edges_used": n_edges,
        "component_mode": "weak_direction_ignored",
        "count": len(pdf),
        "biggest": biggest,
        "biggest_ratio": round(biggest / n_nodes, 6) if n_nodes else None,
        "second_biggest": int(pdf["size"].iloc[1]) if len(pdf) > 1 else 0,
        "nodes_outside_biggest": int(n_nodes - biggest),
        "component_size_sum": component_sum,
        "size_sum_matches_nodes": component_sum == n_nodes,
    }
    return stats, pdf, n_nodes


def strong_components_nx(tag):
    """NetworkX 强连通。只应在边数低于阈值时调用。"""
    import networkx as nx
    import pandas as pd
    import pyarrow.parquet as pq

    from common import edges_path

    table = pq.read_table(str(edges_path(tag)), columns=["src", "dst"])
    graph = nx.DiGraph()
    graph.add_edges_from(zip(table.column("src").to_numpy(), table.column("dst").to_numpy()))

    sizes = sorted((len(component) for component in nx.strongly_connected_components(graph)), reverse=True)
    n_nodes = graph.number_of_nodes()
    biggest = sizes[0] if sizes else 0
    component_sum = sum(sizes)
    pdf = pd.DataFrame({
        "component": range(1, len(sizes) + 1),
        "size": sizes,
    })
    stats = {
        "kind": "strong",
        "count": len(sizes),
        "biggest": biggest,
        "biggest_ratio": round(biggest / n_nodes, 6) if n_nodes else None,
        "second_biggest": sizes[1] if len(sizes) > 1 else 0,
        "nodes_outside_biggest": int(n_nodes - biggest),
        "component_size_sum": component_sum,
        "size_sum_matches_nodes": component_sum == n_nodes,
        "engine": "networkx",
    }
    return stats, pdf


def k_core_nx(tag, n_nodes):
    """对无向投影做 k-core 分解，返回精确 core number 分布。"""
    import networkx as nx
    import pandas as pd
    import pyarrow.parquet as pq

    from common import edges_path, vertices_path

    edges = pq.read_table(str(edges_path(tag)), columns=["src", "dst"])
    graph = nx.Graph()
    graph.add_edges_from(zip(edges.column("src").to_numpy(), edges.column("dst").to_numpy()))

    # 01_load 的顶点表覆盖边表所有端点；显式加入可防止未来出现孤立点。
    vertices = pq.read_table(str(vertices_path(tag)), columns=["id"])
    graph.add_nodes_from(vertices.column("id").to_numpy())
    self_loops_removed = nx.number_of_selfloops(graph)
    graph.remove_edges_from(nx.selfloop_edges(graph))

    core_number = nx.core_number(graph)
    counts = Counter(core_number.values())
    rows = [{"core": int(k), "node_count": int(v)} for k, v in sorted(counts.items())]
    pdf = pd.DataFrame(rows)
    if len(pdf):
        pdf["nodes_remaining"] = pdf["node_count"][::-1].cumsum()[::-1].astype(int)
        max_core = int(pdf["core"].max())
        max_core_nodes = int(pdf.loc[pdf["core"] == max_core, "node_count"].iloc[0])
    else:
        pdf = pd.DataFrame(columns=["core", "node_count", "nodes_remaining"])
        max_core = 0
        max_core_nodes = 0

    stats = {
        "kind": "k_core",
        "graph_projection": "undirected",
        "directed_or_input_edges": int(edges.num_rows),
        "undirected_edges": int(graph.number_of_edges()),
        "self_loops_removed": int(self_loops_removed),
        "edge_deduplication": "nx.Graph 将反向边、重复边和自环按无向简单图口径合并；自环已删除",
        "max_core": max_core,
        "max_core_nodes": max_core_nodes,
        "max_core_ratio": round(max_core_nodes / n_nodes, 6) if n_nodes else None,
        "engine": "networkx",
        "nodes": int(n_nodes),
        "core_number_sum_matches_nodes": sum(counts.values()) == n_nodes,
        "level_counts": [
            {"core": int(row["core"]), "node_count": int(row["node_count"])}
            for _, row in pdf.iterrows()
        ],
    }
    return stats, pdf


def main():
    args = parse_args()
    tag = args.dataset
    base = base_dataset(tag)
    scope = scope_info(tag)
    t0 = time.perf_counter()

    spark = get_spark(
        "03_components_" + tag,
        master=args.master,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.partitions,
    )

    strong_stats = None
    strong_pdf = None
    strong_skip_reason = None
    weak_stats = None
    weak_pdf = None
    n_nodes = 0
    n_edges = 0

    try:
        edges = load_edges(spark, tag).cache()
        vertices = load_vertices(spark, tag).cache()
        n_nodes = vertices.count()
        n_edges = edges.count()
        print("[%.1fs] tag=%s 顶点 %d / 输入边 %d / 口径=%s"
              % (time.perf_counter() - t0, tag, n_nodes, n_edges, scope["scope"]))

        t = time.perf_counter()
        weak_stats, weak_pdf, weak_nodes = weak_components(spark, edges, vertices, n_edges)
        if weak_nodes != n_nodes:
            raise RuntimeError("弱连通计算前后节点数不一致：%d != %d" % (weak_nodes, n_nodes))
        weak_stats["scope"] = scope["scope"]
        weak_stats["runtime_seconds"] = round(time.perf_counter() - t, 2)
        print("[%.1fs] 弱连通：%d 个分量，最大 %d（%.2f%%）"
              % (weak_stats["runtime_seconds"], weak_stats["count"], weak_stats["biggest"],
                 weak_stats["biggest_ratio"] * 100))

        if base in UNDIRECTED_DATASETS and not args.force_scc:
            strong_skip_reason = ("Facebook 是无向好友图；弱连通与无向连通等价，"
                                  "强连通在该口径下没有分析意义")
            print("  [跳过强连通] " + strong_skip_reason)
        elif args.skip_strong:
            strong_skip_reason = "用户通过 --skip-strong 跳过强连通"
            print("  [跳过强连通] " + strong_skip_reason)
        elif n_edges > NETWORKX_EDGE_LIMIT:
            strong_skip_reason = ("边数 %d 超过 NetworkX 上限 %d；强连通只保留抽样结果"
                                  % (n_edges, NETWORKX_EDGE_LIMIT))
            print("  [跳过强连通] " + strong_skip_reason)
        else:
            t = time.perf_counter()
            strong_stats, strong_pdf = strong_components_nx(tag)
            strong_stats["scope"] = scope["scope"]
            strong_stats["runtime_seconds"] = round(time.perf_counter() - t, 2)
            strong_stats["component_size_sum"] = int(strong_pdf["size"].sum()) if len(strong_pdf) else 0
            strong_stats["size_sum_matches_nodes"] = strong_stats["component_size_sum"] == n_nodes
            print("[%.1fs] 强连通：%d 个分量，最大 %d（%.2f%%）"
                  % (strong_stats["runtime_seconds"], strong_stats["count"], strong_stats["biggest"],
                     strong_stats["biggest_ratio"] * 100))
    finally:
        spark.stop()

    import pandas as pd

    def size_distribution(pdf, kind):
        """按分量大小聚合成“大小 × 次数”，避免百万级单节点 SCC 撑大 CSV。"""
        distribution = (
            pdf.groupby("size")
            .size()
            .reset_index(name="component_count")
            .rename(columns={"size": "component_size"})
        )
        distribution["node_count"] = (
            distribution["component_size"] * distribution["component_count"]
        )
        distribution.insert(0, "dataset", tag)
        distribution.insert(1, "kind", kind)
        distribution.insert(2, "scope", scope["scope"])
        return distribution

    frames = [size_distribution(weak_pdf, "weak")]
    if strong_pdf is not None:
        frames.append(size_distribution(strong_pdf, "strong"))
    save_csv(pd.concat(frames, ignore_index=True), "%s_components_sizes" % tag)

    kcore_stats = None
    kcore_skip_reason = None
    if args.skip_kcore:
        kcore_skip_reason = "用户通过 --skip-kcore 跳过 k-core"
    elif n_edges > NETWORKX_EDGE_LIMIT:
        kcore_skip_reason = ("边数 %d 超过 NetworkX 上限 %d；k-core 保留抽样结果"
                             % (n_edges, NETWORKX_EDGE_LIMIT))
    else:
        t = time.perf_counter()
        kcore_stats, kcore_pdf = k_core_nx(tag, n_nodes)
        kcore_stats["scope"] = scope["scope"]
        kcore_stats["runtime_seconds"] = round(time.perf_counter() - t, 2)
        kcore_pdf.insert(0, "dataset", tag)
        kcore_pdf.insert(1, "kind", "k_core")
        kcore_pdf.insert(2, "scope", scope["scope"])
        save_csv(kcore_pdf, "%s_kcore_sizes" % tag)
        kcore_summary = {
            "dataset": base,
            "tag": tag,
            "graph_type": "undirected_projection",
            "scope": scope["scope"],
            "sample_frac": scope["sample_frac"],
            "sample_mode": scope["sample_mode"],
            "nodes": kcore_stats["nodes"],
            "input_edges": n_edges,
            "undirected_edges": kcore_stats["undirected_edges"],
            "self_loops_removed": kcore_stats["self_loops_removed"],
            "max_core": kcore_stats["max_core"],
            "max_core_nodes": kcore_stats["max_core_nodes"],
            "max_core_ratio": kcore_stats["max_core_ratio"],
            "level_counts": kcore_stats["level_counts"],
            "sizes_csv": "results/%s_kcore_sizes.csv" % tag,
            "engine": kcore_stats["engine"],
            "runtime_seconds": kcore_stats["runtime_seconds"],
            "edge_deduplication": kcore_stats["edge_deduplication"],
            "core_number_sum_matches_nodes": kcore_stats["core_number_sum_matches_nodes"],
        }
        save_json(kcore_summary, "%s_kcore_summary" % tag)
        print("[%.1fs] k-core：最大 core=%d，节点 %d（%.2f%%，无向投影）"
              % (kcore_stats["runtime_seconds"], kcore_stats["max_core"],
                 kcore_stats["max_core_nodes"], kcore_stats["max_core_ratio"] * 100))

    strong_over_weak = None
    if strong_stats and weak_stats and weak_stats["biggest"]:
        strong_over_weak = round(strong_stats["biggest"] / weak_stats["biggest"], 4)

    summary = {
        "dataset": base,
        "tag": tag,
        "graph_type": "undirected" if base in UNDIRECTED_DATASETS else "directed",
        "scope": scope["scope"],
        "sample_frac": scope["sample_frac"],
        "sample_mode": scope["sample_mode"],
        "nodes": n_nodes,
        "input_edges": n_edges,
        "directed_edges": n_edges if base not in UNDIRECTED_DATASETS else None,
        "undirected_projection_edges": (
            kcore_stats["undirected_edges"] if kcore_stats else None
        ),
        "weak": weak_stats,
        "strong": strong_stats,
        "strong_skip_reason": strong_skip_reason,
        "strong_over_weak": strong_over_weak,
        "kcore": kcore_stats,
        "kcore_skip_reason": kcore_skip_reason,
        "max_core_ratio": kcore_stats["max_core_ratio"] if kcore_stats else None,
        "components_sizes_csv_layout": "按分量大小聚合：node_count = component_size * component_count",
    }
    save_json(summary, "%s_components_summary" % tag)

    ps.setup()
    import matplotlib.pyplot as plt

    top = weak_pdf.head(20)
    positions = list(range(1, len(top) + 1))
    fig, ax = plt.subplots()
    ax.bar(positions, top["size"], color=ps.COLORS[0])
    ax.set_yscale("log")
    ax.set_xticks(positions)
    if len(top) == 1:
        ax.set_xlim(0.5, 1.5)
        ax.text(1, top["size"].iloc[0], "%d" % top["size"].iloc[0],
                ha="center", va="bottom")
    ax.set_xlabel("弱连通分量排名")
    ax.set_ylabel("节点数（对数轴）")
    label = {"facebook": "Facebook", "livejournal": "LiveJournal"}.get(base, base)
    sample_text = "（%.0f%% 抽样）" % (scope["sample_frac"] * 100) if scope["scope"] == "sample" else "（全量）"
    ax.set_title("%s%s 前 20 大弱连通分量" % (label, sample_text))
    ax.text(0.99, 0.95, "共 %d 个分量，最大占 %.2f%%"
            % (weak_stats["count"], weak_stats["biggest_ratio"] * 100),
            transform=ax.transAxes, ha="right", va="top")
    ps.savefig(fig, "%s_components.png" % tag)

    print("\n===== 连通性结论 =====")
    print("  口径：%s，弱连通基于无向投影" % scope["scope"])
    print("  弱连通：%d 个分量，最大 %d 个节点（%.2f%%）"
          % (weak_stats["count"], weak_stats["biggest"], weak_stats["biggest_ratio"] * 100))
    if strong_stats:
        print("  强连通：%d 个分量，最大 %d 个节点（%.2f%%）"
              % (strong_stats["count"], strong_stats["biggest"], strong_stats["biggest_ratio"] * 100))
        print("  强/弱 = %.4f（按最大分量比较）" % strong_over_weak)
    if kcore_stats:
        print("  k-core：最大 core=%d，占全部节点 %.2f%%（无向投影）"
              % (kcore_stats["max_core"], kcore_stats["max_core_ratio"] * 100))
    print("  总耗时 %.2f 秒" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
