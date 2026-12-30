# -*- coding: utf-8 -*-
"""
07_community_core_assets.py —— B 任务：社区与核心结构分析层资产。

职责：
    1. Facebook 人工圈子归属（按 ego 隔离、保留完整多归属数组）
    2. Facebook Louvain 节点级社区归属（全量图 + 10 个 ego 网络）
    3. LiveJournal 1% 边抽样（livejournal_e1）LPA 节点级社区归属
    4. Facebook / livejournal_e1 的无向投影 k-core 核心数
    5. 社区汇总、跨社区边统计（写入分析层 Parquet，并输出页面可用的紧凑结果）

分析层 Parquet 位于 data/parquet/（已被 .gitignore 忽略），
不写 results/graph_views/（那是 A 的目录）。

用法：
    .venv\\Scripts\\python.exe src\\07_community_core_assets.py --part facebook
    .venv\\Scripts\\python.exe src\\07_community_core_assets.py --part lpa
    .venv\\Scripts\\python.exe src\\07_community_core_assets.py --part core
    .venv\\Scripts\\python.exe src\\07_community_core_assets.py --part all
"""
import argparse
import gzip
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from common import PARQUET, PROJECT_ROOT, RAW, RESULTS, save_csv, save_json  # noqa: E402

FACEBOOK_DIR = RAW / "facebook" / "facebook"
FACEBOOK_COMBINED_GZ = RAW / "facebook_combined.txt.gz"
FACEBOOK_COMBINED_TXT = RAW / "facebook_combined.txt"
EGOS = [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]
LOUVAIN_SEED_FULL = 1
LOUVAIN_SEED_EGO = 42
LPA_TAG = "livejournal_e1"
LPA_MAX_ITER = 10
LPA_EDGE_PROCESSING = "canonical_unordered_pairs_self_loops_removed_deduplicated"
TOP_COMMUNITIES = 100
TOP_INTER_EDGES = 200


# ---------------------------------------------------------------------------
# 通用读写
# ---------------------------------------------------------------------------
def rel_path(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()


def write_parquet_dir(directory, table):
    """写出单个 part 文件到目录，重复运行前清空旧目录。"""
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "part-00000.parquet"
    pq.write_table(table, str(path))
    print("  已写出 %s（%d 行）" % (rel_path(path), table.num_rows))
    return path


def read_json_result(name):
    with open(RESULTS / (name + ".json"), "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_csv_result(name):
    return pd.read_csv(RESULTS / (name + ".csv"), encoding="utf-8-sig")


def read_facebook_combined_graph():
    if FACEBOOK_COMBINED_GZ.exists():
        opener, path = gzip.open, FACEBOOK_COMBINED_GZ
    elif FACEBOOK_COMBINED_TXT.exists():
        opener, path = open, FACEBOOK_COMBINED_TXT
    else:
        raise FileNotFoundError("缺少 facebook_combined.txt.gz / facebook_combined.txt")
    graph = nx.Graph()
    with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                graph.add_edge(int(parts[0]), int(parts[1]))
    return graph


def read_facebook_ego_graph(ego):
    edges = np.loadtxt(FACEBOOK_DIR / ("%d.edges" % ego), dtype=np.int64)
    if edges.ndim == 1:
        edges = edges.reshape(1, -1)
    graph = nx.Graph()
    graph.add_edges_from(map(tuple, edges.tolist()))
    return graph


def read_circle_lines(ego):
    circles = []
    with open(FACEBOOK_DIR / ("%d.circles" % ego), "r", encoding="utf-8", errors="ignore") as handle:
        for idx, line in enumerate(handle):
            tokens = line.split()
            if not tokens:
                continue
            circle_id = tokens[0] if tokens[0].startswith("circle") else ("circle%d" % idx)
            members = [int(x) for x in tokens[1:] if x.strip().lstrip("-").isdigit()]
            if members:
                circles.append((circle_id, members))
    return circles


def canonical_group_ids(partition, node_order=None):
    """把 Louvain 原始簇号规范成稳定可读的 community0..k（按规模降序，再按最小节点 id）。"""
    members = {}
    for node, raw in partition.items():
        members.setdefault(int(raw), []).append(int(node))
    ordered = sorted(
        members.items(),
        key=lambda item: (-len(item[1]), min(item[1])),
    )
    return {raw: "community%d" % rank for rank, (raw, _) in enumerate(ordered)}


# ---------------------------------------------------------------------------
# Facebook 人工圈子
# ---------------------------------------------------------------------------
def build_facebook_circles():
    print("===== Facebook 人工圈子归属 =====")
    started = time.perf_counter()
    rows = []
    ego_rows = []
    for ego in EGOS:
        graph = read_facebook_ego_graph(ego)
        nodes = set(int(n) for n in graph.nodes())
        circles = read_circle_lines(ego)
        raw_count = sum(len(members) for _, members in circles)
        kept = 0
        outside = 0
        circle_nodes = {}
        for circle_id, members in circles:
            for node in members:
                if node in nodes:
                    rows.append({"ego": int(ego), "node_id": int(node), "circle_id": circle_id})
                    kept += 1
                    circle_nodes.setdefault(node, set()).add(circle_id)
                else:
                    outside += 1
        multi = sum(1 for value in circle_nodes.values() if len(value) > 1)
        max_per_node = max((len(value) for value in circle_nodes.values()), default=0)
        ego_rows.append({
            "dataset": "facebook",
            "scope": "full",
            "ego": int(ego),
            "nodes": int(graph.number_of_nodes()),
            "edges": int(graph.number_of_edges()),
            "circles": int(len(circles)),
            "raw_memberships": int(raw_count),
            "kept_memberships": int(kept),
            "outside_memberships": int(outside),
            "labelled_nodes": int(len(circle_nodes)),
            "multi_membership_nodes": int(multi),
            "max_circles_per_node": int(max_per_node),
        })
        print("  ego %-5d 圈子 %-3d 归属行 %-4d（原图外成员 %d）多归属节点 %d"
              % (ego, len(circles), kept, outside, multi))

    table = pa.table(
        {
            "ego": pa.array([row["ego"] for row in rows], type=pa.int64()),
            "node_id": pa.array([row["node_id"] for row in rows], type=pa.int64()),
            "circle_id": pa.array([row["circle_id"] for row in rows], type=pa.string()),
        },
        schema=pa.schema([
            pa.field("ego", pa.int64(), nullable=False),
            pa.field("node_id", pa.int64(), nullable=False),
            pa.field("circle_id", pa.string(), nullable=False),
        ]),
    )
    target = PARQUET / "facebook" / "ads" / "circle_memberships"
    write_parquet_dir(target, table)

    df = pd.DataFrame(ego_rows)
    save_csv(df, "facebook_circle_memberships_by_ego")
    save_json({
        "dataset": "facebook",
        "tag": "facebook",
        "scope": "full",
        "sample_frac": 1.0,
        "graph_type": "undirected",
        "algorithm": "source_circles",
        "complete_memberships": True,
        "multi_membership_policy": "保留节点在所有圈子的完整归属，未按首个圈子截断",
        "outside_membership_policy": "圆圈文件中不属于该 ego 网络节点集合的成员不计入归属表，数量单独记录",
        "ego_count": int(len(ego_rows)),
        "egos": [int(ego) for ego in EGOS],
        "total_circles": int(df["circles"].sum()),
        "total_raw_memberships": int(df["raw_memberships"].sum()),
        "total_kept_memberships": int(df["kept_memberships"].sum()),
        "total_outside_memberships": int(df["outside_memberships"].sum()),
        "total_labelled_nodes_per_ego": int(df["labelled_nodes"].sum()),
        "total_multi_membership_nodes": int(df["multi_membership_nodes"].sum()),
        "assignment_path": rel_path(target),
        "by_ego_csv": "results/facebook_circle_memberships_by_ego.csv",
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "note": "圈子归属按 ego 隔离保存；同一 node_id 在不同 ego 中是独立记录，不能跨 ego 合并。",
    }, "facebook_circle_memberships_summary")


# ---------------------------------------------------------------------------
# Facebook Louvain 节点归属 + 社区汇总 + 跨社区边
# ---------------------------------------------------------------------------
def community_edge_tables(graph, node_to_group, group_ids, dataset, scope, algorithm, seed, extra):
    """返回社区汇总行、跨社区边行。graph 为无向简单图。"""
    internal = Counter()
    external = Counter()
    cross = Counter()
    for u, v in graph.edges():
        gu, gv = node_to_group[u], node_to_group[v]
        if gu == gv:
            internal[gu] += 1
        else:
            external[gu] += 1
            external[gv] += 1
            key = (gu, gv) if gu <= gv else (gv, gu)
            cross[key] += 1

    sizes = Counter(node_to_group.values())
    total_nodes = graph.number_of_nodes()
    summary_rows = []
    for group_id in group_ids:
        row = dict(extra)
        row.update({
            "dataset": dataset,
            "scope": scope,
            "algorithm": algorithm,
            "seed": int(seed),
            "group_id": group_id,
            "community_size": int(sizes.get(group_id, 0)),
            "share_of_nodes": round(sizes.get(group_id, 0) / total_nodes, 6) if total_nodes else 0.0,
            "internal_edges": int(internal.get(group_id, 0)),
            "external_edges": int(external.get(group_id, 0)),
        })
        summary_rows.append(row)

    edge_rows = []
    for (a, b), weight in sorted(cross.items(), key=lambda item: (-item[1], item[0])):
        row = dict(extra)
        row.update({
            "dataset": dataset,
            "scope": scope,
            "algorithm": algorithm,
            "seed": int(seed),
            "source_group": a,
            "target_group": b,
            "weight": int(weight),
        })
        edge_rows.append(row)
    return summary_rows, edge_rows


def build_facebook_louvain():
    import community as community_louvain

    print("===== Facebook Louvain 节点级社区归属（全量图） =====")
    graph = read_facebook_combined_graph()
    started = time.perf_counter()
    partition = community_louvain.best_partition(graph, random_state=LOUVAIN_SEED_FULL, weight="weight")
    modularity = float(community_louvain.modularity(partition, graph))
    elapsed = time.perf_counter() - started
    raw_to_group = canonical_group_ids(partition)
    node_to_group = {int(node): raw_to_group[int(raw)] for node, raw in partition.items()}
    group_ids = sorted(set(node_to_group.values()), key=lambda g: int(g.replace("community", "")))

    stability = read_csv_result("facebook_louvain_stability")
    seed_row = stability[stability["seed"] == LOUVAIN_SEED_FULL].iloc[0]
    assert int(seed_row["communities"]) == len(group_ids), "Louvain 社区数与稳定性结果不一致"
    assert abs(float(seed_row["modularity"]) - modularity) < 1e-5, "Louvain 模块度与稳定性结果不一致"
    assert int(seed_row["largest_community"]) == max(Counter(node_to_group.values()).values())

    ordered_nodes = sorted(node_to_group)
    table = pa.table(
        {
            "node_id": pa.array(ordered_nodes, type=pa.int64()),
            "group_id": pa.array([node_to_group[n] for n in ordered_nodes], type=pa.string()),
        },
        schema=pa.schema([
            pa.field("node_id", pa.int64(), nullable=False),
            pa.field("group_id", pa.string(), nullable=False),
        ]),
    )
    target = PARQUET / "facebook" / "ads" / "community_assignments" / "algorithm=louvain"
    write_parquet_dir(target, table)

    summary_rows, edge_rows = community_edge_tables(
        graph, node_to_group, group_ids,
        dataset="facebook", scope="full", algorithm="louvain", seed=LOUVAIN_SEED_FULL, extra={},
    )
    save_csv(pd.DataFrame(summary_rows), "facebook_louvain_community_summary")
    save_csv(pd.DataFrame(edge_rows), "facebook_louvain_inter_community_edges")

    sizes = Counter(node_to_group.values())
    largest = max(sizes.values())
    save_json({
        "dataset": "facebook",
        "tag": "facebook",
        "scope": "full",
        "sample_frac": 1.0,
        "graph_type": "undirected",
        "algorithm": "louvain",
        "implementation": "python-louvain best_partition",
        "seed": LOUVAIN_SEED_FULL,
        "weight": "weight",
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "covered_nodes": int(len(node_to_group)),
        "coverage": 1.0,
        "communities": int(len(group_ids)),
        "largest_community": int(largest),
        "largest_community_ratio": round(largest / graph.number_of_nodes(), 6),
        "modularity": round(modularity, 6),
        "inter_community_edge_pairs": int(len(edge_rows)),
        "cross_community_edges": int(sum(row["weight"] for row in edge_rows)),
        "assignment_path": rel_path(target),
        "community_summary_csv": "results/facebook_louvain_community_summary.csv",
        "inter_community_edges_csv": "results/facebook_louvain_inter_community_edges.csv",
        "stability_csv": "results/facebook_louvain_stability.csv",
        "runtime_seconds": round(elapsed, 3),
        "note": "全量 facebook_combined 无向图；seed=1 与稳定性表第一行一致，跨社区边按无向无序社区对聚合。",
    }, "facebook_louvain_assignments_summary")
    print("  社区 %d，模块度 %.6f，覆盖 %d/%d 节点"
          % (len(group_ids), modularity, len(node_to_group), graph.number_of_nodes()))


def build_facebook_ego_louvain():
    import community as community_louvain

    print("===== Facebook ego 网络 Louvain 节点级社区归属 =====")
    started = time.perf_counter()
    all_rows = []
    summary_rows = []
    edge_rows = []
    ego_summaries = []
    circles_nmi = read_csv_result("facebook_circles_nmi").set_index("ego")

    for ego in EGOS:
        graph = read_facebook_ego_graph(ego)
        partition = community_louvain.best_partition(graph, random_state=LOUVAIN_SEED_EGO, weight="weight")
        modularity = float(community_louvain.modularity(partition, graph))
        raw_to_group = canonical_group_ids(partition)
        node_to_group = {}
        for node, raw in partition.items():
            local = raw_to_group[int(raw)]
            group_id = "ego%d:%s" % (ego, local)
            node_to_group[int(node)] = group_id
            all_rows.append({"ego": int(ego), "node_id": int(node), "group_id": group_id})

        group_ids = sorted(set(node_to_group.values()))
        summary, edges = community_edge_tables(
            graph, node_to_group, group_ids,
            dataset="facebook", scope="full", algorithm="louvain_ego", seed=LOUVAIN_SEED_EGO,
            extra={"ego": int(ego)},
        )
        summary_rows.extend(summary)
        edge_rows.extend(edges)

        expected = circles_nmi.loc[ego]
        assert int(expected["nodes"]) == graph.number_of_nodes()
        assert abs(float(expected["modularity"]) - modularity) < 1e-5
        assert int(expected["largest_community"]) == max(Counter(node_to_group.values()).values())
        ego_summaries.append({
            "ego": int(ego),
            "nodes": int(graph.number_of_nodes()),
            "edges": int(graph.number_of_edges()),
            "covered_nodes": int(len(node_to_group)),
            "coverage": 1.0,
            "communities": int(len(group_ids)),
            "modularity": round(modularity, 6),
            "largest_community": int(expected["largest_community"]),
            "largest_community_ratio": round(float(expected["largest_community_ratio"]), 6),
            "nmi_to_first_circle": round(float(expected["nmi"]), 6),
        })
        print("  ego %-5d 节点 %-5d 社区 %-3d modularity %.6f"
              % (ego, graph.number_of_nodes(), len(group_ids), modularity))

    df = pd.DataFrame(all_rows)
    table = pa.table(
        {
            "ego": pa.array(df["ego"].astype("int64").tolist(), type=pa.int64()),
            "node_id": pa.array(df["node_id"].astype("int64").tolist(), type=pa.int64()),
            "group_id": pa.array(df["group_id"].astype(str).tolist(), type=pa.string()),
        },
        schema=pa.schema([
            pa.field("ego", pa.int64(), nullable=False),
            pa.field("node_id", pa.int64(), nullable=False),
            pa.field("group_id", pa.string(), nullable=False),
        ]),
    )
    target = PARQUET / "facebook" / "ads" / "community_assignments" / "algorithm=louvain_ego"
    write_parquet_dir(target, table)

    save_csv(pd.DataFrame(summary_rows), "facebook_ego_louvain_community_summary")
    save_csv(pd.DataFrame(edge_rows), "facebook_ego_inter_community_edges")
    save_json({
        "dataset": "facebook",
        "tag": "facebook",
        "scope": "full",
        "sample_frac": 1.0,
        "graph_type": "undirected",
        "algorithm": "louvain_ego",
        "implementation": "python-louvain best_partition",
        "seed": LOUVAIN_SEED_EGO,
        "weight": "weight",
        "ego_count": int(len(ego_summaries)),
        "egos": [int(ego) for ego in EGOS],
        "sum_ego_nodes": int(sum(item["nodes"] for item in ego_summaries)),
        "covered_nodes_per_ego": 1.0,
        "per_ego": ego_summaries,
        "assignment_path": rel_path(target),
        "community_summary_csv": "results/facebook_ego_louvain_community_summary.csv",
        "inter_community_edges_csv": "results/facebook_ego_inter_community_edges.csv",
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "note": (
            "Facebook 大屏按每个 ego 网络独立视图展示；不同 ego 可含相同 node_id，"
            "因此归属表带 ego 列并按 ego 命名 group_id（ego<编号>:community<序号>），"
            "每个 ego 内每个节点恰好一行；跨 ego 不可直接合并。"
        ),
    }, "facebook_ego_louvain_assignments_summary")


# ---------------------------------------------------------------------------
# LiveJournal 1% LPA 节点归属 + 社区汇总 + 有向跨社区边
# ---------------------------------------------------------------------------
def build_livejournal_lpa(max_iter=LPA_MAX_ITER):
    """读取 04_community.py 同源保存的 LPA 节点归属，生成社区汇总与跨社区边。"""
    print("===== LiveJournal 1% 边抽样 LPA 社区汇总与跨社区边 =====")
    started = time.perf_counter()
    assignment_path = PARQUET / LPA_TAG / "ads" / "community_assignments" / "algorithm=lpa"
    target = assignment_path
    files = sorted(assignment_path.glob("*.parquet")) if assignment_path.exists() else []
    if not files:
        raise FileNotFoundError(
            "找不到 %s，请先运行：python src/04_community.py --task lpa --dataset %s "
            "--max-iter %d --partitions 64 --driver-memory 2g --repeat 5"
            % (rel_path(assignment_path), LPA_TAG, max_iter)
        )
    assignment = pq.read_table(str(assignment_path), columns=["node_id", "group_id"]).to_pandas()
    assert assignment["node_id"].notna().all() and assignment["group_id"].notna().all()
    assert not assignment["node_id"].duplicated().any(), "LPA 节点归属存在重复 node_id"

    node_to_group = dict(zip(assignment["node_id"].astype(int), assignment["group_id"].astype(str)))
    n_nodes = len(node_to_group)
    group_ids = sorted(set(node_to_group.values()), key=lambda g: int(g.replace("lpa_", "")))
    sizes = Counter(node_to_group.values())

    existing = read_json_result("livejournal_e1_lpa_summary")
    assert int(existing["nodes"]) == n_nodes, "LPA 节点数与既有 summary 不一致"
    assert int(existing["communities"]) == len(group_ids), "LPA 社区数与既有 summary 不一致"
    assert int(existing["largest_community"]) == max(sizes.values()), "LPA 最大社区与既有 summary 不一致"
    assert int(existing["edges"]) == 682014, "LPA 无向投影边数与既有 summary 不一致"

    # 有向原始边上的跨社区边（保留方向）
    raw_edges = pq.read_table(str(PARQUET / LPA_TAG / "edges"), columns=["src", "dst"]).to_pandas()
    raw_edges["src"] = raw_edges["src"].astype("int64")
    raw_edges["dst"] = raw_edges["dst"].astype("int64")
    raw_edges["src_group"] = raw_edges["src"].map(node_to_group)
    raw_edges["dst_group"] = raw_edges["dst"].map(node_to_group)
    assert raw_edges["src_group"].notna().all() and raw_edges["dst_group"].notna().all(), "存在未覆盖节点"

    internal = raw_edges[raw_edges["src_group"] == raw_edges["dst_group"]].groupby("src_group").size()
    cross = raw_edges[raw_edges["src_group"] != raw_edges["dst_group"]]
    out_counts = cross.groupby("src_group").size()
    in_counts = cross.groupby("dst_group").size()
    pair_counts = (
        cross.groupby(["src_group", "dst_group"]).size().reset_index(name="weight")
        .sort_values(["weight", "src_group", "dst_group"], ascending=[False, True, True])
        .reset_index(drop=True)
    )

    inter_table = pa.table(
        {
            "source_group": pa.array(pair_counts["src_group"].astype(str).tolist(), type=pa.string()),
            "target_group": pa.array(pair_counts["dst_group"].astype(str).tolist(), type=pa.string()),
            "weight": pa.array(pair_counts["weight"].astype("int64").tolist(), type=pa.int64()),
        },
        schema=pa.schema([
            pa.field("source_group", pa.string(), nullable=False),
            pa.field("target_group", pa.string(), nullable=False),
            pa.field("weight", pa.int64(), nullable=False),
        ]),
    )
    inter_path = PARQUET / LPA_TAG / "ads" / "inter_community_edges"
    write_parquet_dir(inter_path, inter_table)

    full_sizes = pd.DataFrame({
        "group_id": list(sizes.keys()),
        "community_size": [int(v) for v in sizes.values()],
    })
    full_sizes["internal_edges"] = full_sizes["group_id"].map(internal).fillna(0).astype("int64")
    full_sizes["out_edges"] = full_sizes["group_id"].map(out_counts).fillna(0).astype("int64")
    full_sizes["in_edges"] = full_sizes["group_id"].map(in_counts).fillna(0).astype("int64")
    full_sizes["external_edges"] = full_sizes["out_edges"] + full_sizes["in_edges"]
    full_sizes = full_sizes.sort_values(["community_size", "group_id"], ascending=[False, True]).reset_index(drop=True)
    full_sizes.insert(0, "dataset", LPA_TAG)
    full_sizes.insert(1, "scope", "1%")
    full_sizes.insert(2, "algorithm", "lpa")

    summary_table = pa.table(
        {
            "group_id": pa.array(full_sizes["group_id"].astype(str).tolist(), type=pa.string()),
            "community_size": pa.array(full_sizes["community_size"].astype("int64").tolist(), type=pa.int64()),
            "internal_edges": pa.array(full_sizes["internal_edges"].astype("int64").tolist(), type=pa.int64()),
            "out_edges": pa.array(full_sizes["out_edges"].astype("int64").tolist(), type=pa.int64()),
            "in_edges": pa.array(full_sizes["in_edges"].astype("int64").tolist(), type=pa.int64()),
            "external_edges": pa.array(full_sizes["external_edges"].astype("int64").tolist(), type=pa.int64()),
        },
        schema=pa.schema([
            pa.field("group_id", pa.string(), nullable=False),
            pa.field("community_size", pa.int64(), nullable=False),
            pa.field("internal_edges", pa.int64(), nullable=False),
            pa.field("out_edges", pa.int64(), nullable=False),
            pa.field("in_edges", pa.int64(), nullable=False),
            pa.field("external_edges", pa.int64(), nullable=False),
        ]),
    )
    summary_path = PARQUET / LPA_TAG / "ads" / "community_summary"
    write_parquet_dir(summary_path, summary_table)

    top_comm = full_sizes.head(TOP_COMMUNITIES).copy()
    top_comm.insert(0, "rank", range(1, len(top_comm) + 1))
    top_comm["share_of_nodes"] = (top_comm["community_size"] / n_nodes).round(6)
    top_comm = top_comm[[
        "rank", "dataset", "scope", "algorithm", "group_id", "community_size",
        "share_of_nodes", "internal_edges", "out_edges", "in_edges", "external_edges",
    ]]
    save_csv(top_comm, "livejournal_e1_lpa_top_communities")

    top_edges = pair_counts.head(TOP_INTER_EDGES).copy()
    top_edges.insert(0, "rank", range(1, len(top_edges) + 1))
    top_edges.insert(1, "dataset", LPA_TAG)
    top_edges.insert(2, "scope", "1%")
    top_edges.insert(3, "algorithm", "lpa")
    top_edges = top_edges.rename(columns={"src_group": "source_group", "dst_group": "target_group"})
    save_csv(top_edges, "livejournal_e1_lpa_top_inter_community_edges")

    cross_edge_total = int(pair_counts["weight"].sum())
    largest = int(full_sizes["community_size"].iloc[0])
    elapsed = time.perf_counter() - started
    save_json({
        "dataset": LPA_TAG,
        "tag": LPA_TAG,
        "scope": "1%",
        "sample_frac": 0.01,
        "sample_mode": "edge",
        "graph_type": "undirected_projection",
        "algorithm": "lpa",
        "implementation": "graphframes_label_propagation",
        "edge_processing": LPA_EDGE_PROCESSING,
        "unordered_endpoint_pairs_canonicalized": True,
        "reciprocal_edges_collapsed": True,
        "self_loops_removed": True,
        "max_iter": int(max_iter),
        "shuffle_partitions": existing.get("shuffle_partitions"),
        "repeat": existing.get("repeat"),
        "stability_type": existing.get("stability_type"),
        "random_seed_supported": False,
        "seed": "not_supported",
        "nodes": int(n_nodes),
        "covered_nodes": int(len(node_to_group)),
        "coverage": 1.0,
        "undirected_edges": int(existing["edges"]),
        "directed_edges": int(len(raw_edges)),
        "communities": int(len(group_ids)),
        "largest_community": largest,
        "largest_community_ratio": round(largest / n_nodes, 6),
        "singleton_communities": int((full_sizes["community_size"] == 1).sum()),
        "singleton_community_ratio": round(float((full_sizes["community_size"] == 1).mean()), 6),
        "internal_directed_edges": int(full_sizes["internal_edges"].sum()),
        "cross_community_directed_edges": cross_edge_total,
        "cross_community_edge_share": round(cross_edge_total / len(raw_edges), 6),
        "inter_community_edge_pairs": int(len(pair_counts)),
        "assignment_path": rel_path(target),
        "community_summary_path": rel_path(summary_path),
        "inter_community_edges_path": rel_path(inter_path),
        "top_communities_csv": "results/livejournal_e1_lpa_top_communities.csv",
        "top_inter_community_edges_csv": "results/livejournal_e1_lpa_top_inter_community_edges.csv",
        "edge_direction_note": (
            "跨社区边统计基于原始有向边（689,865 条，含互惠边方向），保留 source→target 方向；"
            "internal_edges/out_edges/in_edges 也按原始有向边统计；community_size 来自 LPA 无向投影划分。"
        ),
        "top_n": {"communities": TOP_COMMUNITIES, "inter_community_edges": TOP_INTER_EDGES},
        "runtime_seconds": round(elapsed, 1),
        "note": (
            "LiveJournal 1%% 边抽样上的 LPA 划分；碎片化社区极多，页面元网络必须标注重点社区选择规则，"
            "不得把全部 %s 个社区画成元网络，也不得外推为全图结论。" % format(len(group_ids), ",")
        ),
    }, "livejournal_e1_lpa_assignments_summary")
    print("  LPA 社区 %d，节点 %d，跨社区有向边 %d（%d 对），耗时 %.1f 秒"
          % (len(group_ids), n_nodes, cross_edge_total, len(pair_counts), elapsed))


# ---------------------------------------------------------------------------
# k-core 核心数
# ---------------------------------------------------------------------------
def build_core(tag):
    print("===== %s 节点级 k-core 核心数 =====" % tag)
    started = time.perf_counter()
    edges = pq.read_table(str(PARQUET / tag / "edges"), columns=["src", "dst"])
    graph = nx.Graph()
    graph.add_edges_from(zip(edges.column("src").to_numpy(), edges.column("dst").to_numpy()))
    vertices = pq.read_table(str(PARQUET / tag / "vertices"), columns=["id"])
    graph.add_nodes_from(vertices.column("id").to_numpy())
    graph.remove_edges_from(nx.selfloop_edges(graph))
    core_number = nx.core_number(graph)
    counts = Counter(core_number.values())
    n_nodes = graph.number_of_nodes()

    existing = read_json_result("%s_kcore_summary" % tag)
    assert int(existing["nodes"]) == n_nodes, "k-core 节点数与既有 summary 不一致"
    assert int(existing["max_core"]) == max(counts), "k-core 最大层与既有 summary 不一致"
    assert int(existing["max_core_nodes"]) == counts[max(counts)], "k-core 最大层节点数与既有 summary 不一致"

    ordered_nodes = sorted(int(n) for n in core_number)
    table = pa.table(
        {
            "node_id": pa.array(ordered_nodes, type=pa.int64()),
            "core_number": pa.array([int(core_number[n]) for n in ordered_nodes], type=pa.int32()),
        },
        schema=pa.schema([
            pa.field("node_id", pa.int64(), nullable=False),
            pa.field("core_number", pa.int32(), nullable=False),
        ]),
    )
    target = PARQUET / tag / "ads" / "core_assignments"
    write_parquet_dir(target, table)

    scope = existing.get("scope", "full")
    sample_frac = existing.get("sample_frac", 1.0)
    base = "facebook" if tag == "facebook" else "livejournal"
    save_json({
        "dataset": base,
        "tag": tag,
        "scope": scope,
        "sample_frac": sample_frac,
        "sample_mode": existing.get("sample_mode"),
        "graph_type": "undirected_projection",
        "algorithm": "k_core",
        "implementation": "networkx.core_number",
        "nodes": int(n_nodes),
        "covered_nodes": int(len(core_number)),
        "coverage": 1.0,
        "input_edges": int(edges.num_rows),
        "undirected_edges": int(graph.number_of_edges()),
        "self_loops_removed": int(existing.get("self_loops_removed", 0)),
        "min_core": int(min(counts)),
        "max_core": int(max(counts)),
        "max_core_nodes": int(counts[max(counts)]),
        "max_core_ratio": round(counts[max(counts)] / n_nodes, 6),
        "core_number_sum_matches_nodes": sum(counts.values()) == n_nodes,
        "level_counts": [{"core": int(k), "node_count": int(v)} for k, v in sorted(counts.items())],
        "assignment_path": rel_path(target),
        "core_layer_structure_csv": "results/%s_kcore_sizes.csv" % tag,
        "formal_summary_json": "results/%s_kcore_summary.json" % tag,
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "note": "k-core 在无向投影上计算（自环已删、重边合并）；graph_type=undirected_projection。",
    }, "%s_core_assignments_summary" % tag)
    print("  %s 最大 core=%d，节点 %d/%d，耗时 %.2f 秒"
          % (tag, max(counts), counts[max(counts)], n_nodes, time.perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description="生成 B 任务社区与核心结构分析层资产")
    parser.add_argument("--part", choices=["facebook", "lpa", "core", "all"], default="all")
    parser.add_argument("--max-iter", type=int, default=LPA_MAX_ITER)
    parser.add_argument("--driver-memory", default="6g")
    parser.add_argument("--partitions", type=int, default=200)
    args = parser.parse_args()

    if args.part in ("facebook", "all"):
        build_facebook_circles()
        build_facebook_louvain()
        build_facebook_ego_louvain()
    if args.part in ("lpa", "all"):
        build_livejournal_lpa(args.max_iter)
    if args.part in ("core", "all"):
        build_core("facebook")
        build_core("livejournal_e1")


if __name__ == "__main__":
    main()
