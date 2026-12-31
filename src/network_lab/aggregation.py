# -*- coding: utf-8 -*-
"""模块 4：社交关系聚集特征。

正式口径：

- Facebook：全量无向好友图上的三角形、局部/平均聚类、度数同配、
  Louvain 社区内部密度和跨社区比例；
- LiveJournal：只使用 ``livejournal_e1`` 的 1% 边抽样。三角形与聚类在
  该样本的无向投影上精确计算，并明确标记为“样本内精确”，不外推全图；
- LiveJournal 互惠率在有向边上计算，删除自环与重复边，同时保存分子和分母；
- LiveJournal 同配性主指标使用 ``in_degree + out_degree``，并附
  ``out_degree(src)`` 与 ``in_degree(dst)`` 的补充相关；
- 最短路径使用固定种子从最大分量选取固定地标做 BFS，同时报告可连通比例、
  有限路径平均值和不可达节点，不在断图上把不可达路径填成 0。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import networkx as nx
import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab.framework import (  # noqa: E402
    DERIVED_PARQUET_ROOT,
    GRAPH_VIEW_DIRECTED,
    GRAPH_VIEW_UNDIRECTED_PROJECTION,
    PARQUET_ROOT,
    RESULTS_ROOT,
    ModuleScope,
    assignments_dir,
    load_graph,
    load_module_summary,
    resolve_parquet_root,
    write_csv_file,
    write_module_summary,
    write_parquet_part,
)

try:
    import community as community_louvain
except ImportError:  # pragma: no cover - requirements.txt 固定了 python-louvain
    community_louvain = None


MODULE = "aggregation"
ALGORITHM_VERSION = "aggregation-v1"
LANDMARK_SEED = 20261230
LANDMARK_COUNT = 24
LOUVAIN_SEED = 1
TOP_COMMUNITIES = 100
TOP_CROSS_EDGE_PAIRS = 100


class MissingCommunityLabels(RuntimeError):
    """缺少节点级社区归属时停止社区密度计算，不使用猜测值。"""


def _round(value, digits=6):
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _metric(
    *,
    status,
    value,
    scope,
    formula,
    explanation,
    social_meaning,
    method,
):
    return {
        "status": status,
        "value": value,
        "scope": scope,
        "formula": formula,
        "explanation": explanation,
        "social_meaning": social_meaning,
        "method": method,
    }


def _graph_from_input(graph_input, *, directed=False):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(int(node) for node in graph_input.nodes)
    graph.add_edges_from(
        (int(source), int(target))
        for source, target in graph_input.edges[["src", "dst"]].itertuples(
            index=False, name=None
        )
    )
    return graph


def _directed_edges(graph):
    return [
        (int(source), int(target))
        for source, target in graph.edges()
        if int(source) != int(target)
    ]


def _undirected_edges(graph):
    return [
        (int(source), int(target))
        for source, target in graph.edges()
        if int(source) != int(target)
    ]


def triangle_and_clustering(graph):
    """Return exact triangle count, local clustering, and average clustering."""
    per_node_triangles = nx.triangles(graph)
    local = {}
    for node in graph.nodes:
        degree = int(graph.degree(node))
        triangle_participation = int(per_node_triangles.get(node, 0))
        local[int(node)] = (
            2.0 * triangle_participation / (degree * (degree - 1))
            if degree >= 2
            else 0.0
        )
    triangle_total = int(sum(int(value) for value in per_node_triangles.values()) // 3)
    triples = sum(
        int(degree) * (int(degree) - 1) // 2
        for _node, degree in graph.degree()
    )
    return {
        "triangle_count": triangle_total,
        "local_clustering": local,
        "average_local_clustering": (
            sum(local.values()) / len(local) if local else 0.0
        ),
        "global_transitivity": (
            3.0 * triangle_total / triples if triples else 0.0
        ),
        "nodes_with_triangles": int(
            sum(1 for value in per_node_triangles.values() if int(value) > 0)
        ),
        "max_local_clustering": max(local.values()) if local else 0.0,
        "connected_triples": int(triples),
        "triangle_participation": {
            int(node): int(value)
            for node, value in per_node_triangles.items()
        },
    }


def pearson_correlation(xs, ys):
    """Population Pearson correlation; return None when either side is constant."""
    x_values = [float(value) for value in xs]
    y_values = [float(value) for value in ys]
    if len(x_values) != len(y_values) or not x_values:
        return None
    mean_x = sum(x_values) / len(x_values)
    mean_y = sum(y_values) / len(y_values)
    numerator = sum(
        (x_value - mean_x) * (y_value - mean_y)
        for x_value, y_value in zip(x_values, y_values)
    )
    denominator_x = sum((value - mean_x) ** 2 for value in x_values)
    denominator_y = sum((value - mean_y) ** 2 for value in y_values)
    denominator = math.sqrt(denominator_x * denominator_y)
    if denominator == 0:
        return None
    return numerator / denominator


def undirected_degree_assortativity(graph):
    x_values = []
    y_values = []
    for source, target in graph.edges():
        x_values.append(int(graph.degree(source)))
        y_values.append(int(graph.degree(target)))
    return {
        "value": _round(pearson_correlation(x_values, y_values)),
        "edge_observations": len(x_values),
        "definition": "Facebook 无向度在每条无向边两端的 Pearson 相关",
    }


def directed_degree_assortativity(graph):
    in_degree = dict(graph.in_degree())
    out_degree = dict(graph.out_degree())
    total_degree = {
        node: int(in_degree.get(node, 0)) + int(out_degree.get(node, 0))
        for node in graph.nodes
    }
    edges = _directed_edges(graph)
    total_x = [total_degree[source] for source, _target in edges]
    total_y = [total_degree[target] for _source, target in edges]
    out_x = [int(out_degree[source]) for source, _target in edges]
    in_y = [int(in_degree[target]) for _source, target in edges]
    return {
        "value": _round(pearson_correlation(total_x, total_y)),
        "out_in_value": _round(pearson_correlation(out_x, in_y)),
        "edge_observations": len(edges),
        "definition": (
            "总度数=入度+出度；主指标为每条有向边两端总度数的 Pearson 相关，"
            "补充指标为 out_degree(src) 与 in_degree(dst) 的相关"
        ),
    }


def reciprocity_metrics(edges):
    """Directed reciprocity after self-loops and duplicate edges are removed."""
    directed = {
        (int(source), int(target))
        for source, target in edges
        if int(source) != int(target)
    }
    total = len(directed)
    reciprocal_edges = sum(
        1 for source, target in directed if (target, source) in directed
    )
    reciprocal_pairs = reciprocal_edges // 2
    unique_pairs = {tuple(sorted(edge)) for edge in directed}
    return {
        "directed_edges": total,
        "reciprocal_ordered_edges": reciprocal_edges,
        "reciprocal_pairs": reciprocal_pairs,
        "unique_unordered_pairs": len(unique_pairs),
        "rate": reciprocal_edges / total if total else None,
        "pair_share": reciprocal_pairs / len(unique_pairs) if unique_pairs else None,
        "formula": (
            "reciprocity_rate = 存在反向边的有序有向边数 / 全部有序有向边数；"
            "自环已删除，重复边已去重"
        ),
    }


def _canonical_group_ids(partition):
    members = {}
    for node, raw in partition.items():
        members.setdefault(raw, []).append(int(node))
    ordered = sorted(
        members.items(),
        key=lambda item: (-len(item[1]), min(item[1])),
    )
    return {
        raw: "community%d" % rank
        for rank, (raw, _nodes) in enumerate(ordered)
    }


def _read_assignment_parquet(parquet_root, tag, algorithm, expected_nodes):
    relative = Path("community_assignments") / ("algorithm=" + algorithm)
    candidates = [
        Path(parquet_root) / "_derived" / tag / "ads" / relative,
        Path(parquet_root) / tag / "ads" / relative,
    ]
    directory = next(
        (
            path
            for path in candidates
            if path.is_dir() and list(path.glob("*.parquet"))
        ),
        None,
    )
    if directory is None:
        return None
    frame = pq.read_table(
        str(directory), columns=["node_id", "group_id"]
    ).to_pandas()
    if frame["node_id"].duplicated().any():
        raise ValueError("%s 存在重复 node_id" % directory)
    labels = {
        int(row.node_id): str(row.group_id)
        for row in frame.itertuples(index=False)
    }
    if set(labels) != set(int(node) for node in expected_nodes):
        missing = len(set(int(node) for node in expected_nodes) - set(labels))
        extra = len(set(labels) - set(int(node) for node in expected_nodes))
        raise ValueError(
            "%s 节点覆盖不一致：缺 %d，多 %d" % (directory, missing, extra)
        )
    return labels, "data/parquet/%s/ads/%s" % (tag, relative.as_posix())


def _load_result_json(results_root, filename):
    path = Path(results_root) / filename
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def get_community_labels(
    tag, graph, parquet_root, results_root, *, louvain_seed=LOUVAIN_SEED
):
    """Use existing labels when present; Facebook can reproduce Louvain seed=1."""
    if tag == "facebook":
        stored = _read_assignment_parquet(
            parquet_root, tag, "louvain", graph.nodes
        )
        if stored is not None:
            labels, source = stored
            expected = _load_result_json(
                results_root, "facebook_louvain_assignments_summary.json"
            )
            verification = {"available": expected is not None}
            if expected is not None:
                sizes = Counter(labels.values())
                verification.update({
                    "communities_match": len(sizes)
                    == int(expected["communities"]),
                    "largest_match": max(sizes.values())
                    == int(expected["largest_community"]),
                })
                if not all(
                    verification[key]
                    for key in ("communities_match", "largest_match")
                ):
                    raise ValueError("模块 4 读取的 Louvain 归属与既有汇总不一致")
            source_info = {
                "available": True,
                "algorithm": "louvain",
                "implementation": "precomputed_parquet",
                "seed": 1,
                "source": source,
                "verification": verification,
            }
            return labels, source_info
        if community_louvain is None:
            raise MissingCommunityLabels("python-louvain 未安装")
        partition = community_louvain.best_partition(
            graph, random_state=int(louvain_seed), weight="weight"
        )
        modularity = float(
            community_louvain.modularity(partition, graph, weight="weight")
        )
        canonical = _canonical_group_ids(partition)
        labels = {
            int(node): canonical[raw]
            for node, raw in partition.items()
        }
        sizes = Counter(labels.values())
        expected = _load_result_json(
            results_root, "facebook_louvain_assignments_summary.json"
        )
        verification = {"available": expected is not None}
        if expected is not None:
            verification.update({
                "communities_match": len(sizes) == int(expected["communities"]),
                "largest_match": max(sizes.values())
                == int(expected["largest_community"]),
                "modularity_match": abs(
                    modularity - float(expected["modularity"])
                ) < 1e-5,
            })
            if not all(
                verification[key]
                for key in ("communities_match", "largest_match", "modularity_match")
            ):
                raise ValueError("模块 4 Louvain 与既有 Facebook 社区汇总不一致")
        return labels, {
            "available": True,
            "algorithm": "louvain",
            "implementation": "python-louvain best_partition",
            "seed": int(louvain_seed),
            "weight": "weight",
            "modularity": _round(modularity),
            "source": "module4_recomputed_verified",
            "verification": verification,
        }

    stored = _read_assignment_parquet(
        parquet_root, tag, "lpa", graph.nodes
    )
    if stored is None:
        raise MissingCommunityLabels(
            "缺少 data/parquet/livejournal_e1/ads/community_assignments/"
            "algorithm=lpa；请先运行 04_community.py 的 LPA 节点归属步骤"
        )
    labels, source = stored
    expected = _load_result_json(
        results_root, "livejournal_e1_lpa_assignments_summary.json"
    )
    verification = {"available": expected is not None}
    if expected is not None:
        sizes = Counter(labels.values())
        verification.update({
            "communities_match": len(sizes) == int(expected["communities"]),
            "largest_match": max(sizes.values())
            == int(expected["largest_community"]),
        })
        if not all(
            verification[key]
            for key in ("communities_match", "largest_match")
        ):
            raise ValueError("模块 4 读取的 LPA 归属与既有汇总不一致")
    return labels, {
        "available": True,
        "algorithm": "lpa",
        "implementation": "graphframes_label_propagation",
        "max_iter": 10,
        "shuffle_partitions": 64,
        "source": source,
        "verification": verification,
    }


def community_connection_metrics(
    nodes,
    *,
    labels,
    directed_edges,
    undirected_edges,
    directed,
    top_communities=TOP_COMMUNITIES,
    top_cross_edge_pairs=TOP_CROSS_EDGE_PAIRS,
):
    node_list = [int(node) for node in nodes]
    node_counts = Counter(labels[int(node)] for node in node_list)
    internal_directed = Counter()
    cross_directed = 0
    directed_pairs = Counter()
    if directed:
        for source, target in directed_edges:
            source_community = labels[int(source)]
            target_community = labels[int(target)]
            if source_community == target_community:
                internal_directed[source_community] += 1
            else:
                cross_directed += 1
                directed_pairs[(source_community, target_community)] += 1

    internal_undirected = Counter()
    cross_undirected = 0
    undirected_pairs = Counter()
    for source, target in undirected_edges:
        source_community = labels[int(source)]
        target_community = labels[int(target)]
        if source_community == target_community:
            internal_undirected[source_community] += 1
        else:
            cross_undirected += 1
            key = tuple(sorted((source_community, target_community)))
            undirected_pairs[key] += 1

    possible_directed = {
        community: count * (count - 1)
        for community, count in node_counts.items()
    }
    possible_undirected = {
        community: count * (count - 1) // 2
        for community, count in node_counts.items()
    }
    total_possible_directed = sum(possible_directed.values())
    total_possible_undirected = sum(possible_undirected.values())
    total_internal_directed = sum(internal_directed.values())
    total_internal_undirected = sum(internal_undirected.values())
    total_directed_edges = total_internal_directed + cross_directed
    total_undirected_edges = total_internal_undirected + cross_undirected

    rows = []
    ordered_communities = sorted(
        node_counts,
        key=lambda community: (-node_counts[community], community),
    )
    for community in ordered_communities[: int(top_communities)]:
        rows.append({
            "community_id": community,
            "node_count": int(node_counts[community]),
            "undirected_internal_edges": int(internal_undirected[community]),
            "undirected_possible_edges": int(possible_undirected[community]),
            "undirected_density": _round(
                internal_undirected[community]
                / possible_undirected[community]
                if possible_undirected[community]
                else None
            ),
            "directed_internal_edges": (
                int(internal_directed[community]) if directed else None
            ),
            "directed_possible_edges": (
                int(possible_directed[community]) if directed else None
            ),
            "directed_density": (
                _round(
                    internal_directed[community]
                    / possible_directed[community]
                    if possible_directed[community]
                    else None
                )
                if directed
                else None
            ),
        })

    pair_rows = []
    if directed:
        pair_source = directed_pairs
        for (source_community, target_community), edge_count in pair_source.most_common(
            int(top_cross_edge_pairs)
        ):
            pair_rows.append({
                "source_community": source_community,
                "target_community": target_community,
                "edge_count": int(edge_count),
                "direction": "directed",
            })
    else:
        for (community_a, community_b), edge_count in undirected_pairs.most_common(
            int(top_cross_edge_pairs)
        ):
            pair_rows.append({
                "source_community": community_a,
                "target_community": community_b,
                "edge_count": int(edge_count),
                "direction": "undirected",
            })

    summary = {
        "communities": len(node_counts),
        "covered_nodes": len(labels),
        "coverage": _round(len(labels) / len(node_list) if node_list else None),
        "singleton_communities": int(
            sum(1 for count in node_counts.values() if count == 1)
        ),
        "singleton_ratio": _round(
            sum(1 for count in node_counts.values() if count == 1)
            / len(node_counts)
            if node_counts
            else None
        ),
        "undirected_internal_edges": int(total_internal_undirected),
        "undirected_total_edges": int(total_undirected_edges),
        "undirected_cross_community_edges": int(cross_undirected),
        "undirected_cross_community_share": _round(
            cross_undirected / total_undirected_edges
            if total_undirected_edges
            else None
        ),
        "overall_undirected_density": _round(
            total_internal_undirected / total_possible_undirected
            if total_possible_undirected
            else None
        ),
        "directed_internal_edges": (
            int(total_internal_directed) if directed else None
        ),
        "directed_total_edges": (
            int(total_directed_edges) if directed else None
        ),
        "directed_cross_community_edges": (
            int(cross_directed) if directed else None
        ),
        "directed_cross_community_share": (
            _round(
                cross_directed / total_directed_edges
                if total_directed_edges
                else None
            )
            if directed
            else None
        ),
        "overall_directed_density": (
            _round(
                total_internal_directed / total_possible_directed
                if total_possible_directed
                else None
            )
            if directed
            else None
        ),
    }
    return summary, rows, pair_rows


def _largest_component_pool(graph):
    if graph.is_directed():
        component = max(
            nx.weakly_connected_components(graph),
            key=lambda values: (len(values), -min(values)),
        )
        label = "最大弱连通分量"
    else:
        component = max(
            nx.connected_components(graph),
            key=lambda values: (len(values), -min(values)),
        )
        label = "最大连通分量"
    return component, label


def shortest_path_samples(
    graph,
    *,
    landmark_count=LANDMARK_COUNT,
    landmark_seed=LANDMARK_SEED,
    source_ids=None,
):
    """Fixed-seed BFS from landmarks in the largest component."""
    total_nodes = int(graph.number_of_nodes())
    component, component_label = _largest_component_pool(graph)
    component_nodes = sorted(int(node) for node in component)
    if source_ids is None:
        count = min(int(landmark_count), len(component_nodes))
        sources = sorted(
            random.Random(int(landmark_seed)).sample(component_nodes, count)
        )
    else:
        sources = [int(node) for node in source_ids if int(node) in graph]

    rows = []
    all_finite_distances = []
    for source in sources:
        distances = nx.single_source_shortest_path_length(
            graph, source, cutoff=None
        )
        finite_distances = [
            int(distance)
            for node, distance in distances.items()
            if node != source
        ]
        all_finite_distances.extend(finite_distances)
        ordered_distances = sorted(finite_distances)
        if ordered_distances:
            median_distance = (
                ordered_distances[len(ordered_distances) // 2]
                if len(ordered_distances) % 2
                else (
                    ordered_distances[len(ordered_distances) // 2 - 1]
                    + ordered_distances[len(ordered_distances) // 2]
                )
                / 2.0
            )
            mean_distance = sum(ordered_distances) / len(ordered_distances)
            max_distance = ordered_distances[-1]
        else:
            median_distance = mean_distance = max_distance = None
        rows.append({
            "source_id": int(source),
            "reachable_nodes": int(len(distances)),
            "unreachable_nodes": int(total_nodes - len(distances)),
            "reachable_fraction": _round(
                len(distances) / total_nodes if total_nodes else None
            ),
            "finite_pairs": int(len(finite_distances)),
            "mean_finite_distance": _round(mean_distance),
            "median_finite_distance": _round(median_distance),
            "max_finite_distance": max_distance,
        })

    finite_pairs = len(all_finite_distances)
    mean_reachable_fraction = (
        sum(row["reachable_fraction"] for row in rows) / len(rows)
        if rows and all(row["reachable_fraction"] is not None for row in rows)
        else None
    )
    return {
        "landmarks": len(sources),
        "landmark_ids": sources,
        "landmark_seed": int(landmark_seed),
        "source_component": component_label,
        "source_component_nodes": len(component_nodes),
        "source_component_share": _round(
            len(component_nodes) / total_nodes if total_nodes else None
        ),
        "mean_reachable_fraction": _round(mean_reachable_fraction),
        "finite_pairs": int(finite_pairs),
        "mean_finite_distance": _round(
            sum(all_finite_distances) / finite_pairs
            if finite_pairs
            else None
        ),
        "max_finite_distance": (
            max(all_finite_distances) if all_finite_distances else None
        ),
        "method": (
            "在%s内按固定种子抽取地标；每个地标做完整 BFS；"
            "可达比例分母为全图节点，有限路径均值只统计实际可达的非自身节点"
            % component_label
        ),
    }, rows


def _degree_bins(local_clustering, graph):
    rows = []
    degrees = dict(graph.degree())
    for degree in sorted(set(int(value) for value in degrees.values())):
        nodes = [
            int(node)
            for node, value in degrees.items()
            if int(value) == degree
        ]
        values = [local_clustering[int(node)] for node in nodes]
        rows.append({
            "degree": degree,
            "node_count": len(nodes),
            "mean_local_clustering": _round(
                sum(values) / len(values) if values else None
            ),
            "nodes_degree_ge_2": sum(1 for value in values if int(value) >= 2),
        })
    return rows


def _node_metrics_frame(
    *,
    tag,
    scope,
    graph,
    projection_graph,
    local_clustering,
    triangle_participation,
    labels,
    directed,
):
    rows = []
    ordered_nodes = sorted(int(node) for node in graph.nodes)
    for node in ordered_nodes:
        row = {
            "dataset": "livejournal" if tag.startswith("livejournal") else tag,
            "tag": tag,
            "scope": scope.graph_scope,
            "node_id": int(node),
            "projected_degree": int(projection_graph.degree(node)),
            "triangle_participation": int(
                triangle_participation.get(node, 0)
            ),
            "local_clustering": _round(local_clustering[node], 10),
            "community_id": labels[int(node)],
        }
        if directed:
            row.update({
                "in_degree": int(graph.in_degree(node)),
                "out_degree": int(graph.out_degree(node)),
                "total_degree": int(
                    graph.in_degree(node) + graph.out_degree(node)
                ),
            })
        else:
            row["undirected_degree"] = int(graph.degree(node))
        rows.append(row)
    return pd.DataFrame(rows)


def _output_path(results_root):
    return Path(results_root) / MODULE


def run_dataset(
    tag,
    *,
    parquet_root=PARQUET_ROOT,
    results_root=RESULTS_ROOT,
    derived_root=DERIVED_PARQUET_ROOT,
    landmark_count=LANDMARK_COUNT,
    landmark_seed=LANDMARK_SEED,
    louvain_seed=LOUVAIN_SEED,
    top_communities=TOP_COMMUNITIES,
    top_cross_edge_pairs=TOP_CROSS_EDGE_PAIRS,
):
    """Compute and write all module-4 assets for facebook or livejournal_e1."""
    if tag not in {"facebook", "livejournal_e1"}:
        raise ValueError("模块 4 只支持 facebook / livejournal_e1：%s" % tag)
    started = time.perf_counter()
    parquet_root = resolve_parquet_root(parquet_root)
    results_root = Path(results_root)
    derived_root = Path(derived_root)

    if tag == "facebook":
        graph_input = load_graph(
            tag, view=GRAPH_VIEW_UNDIRECTED_PROJECTION, parquet_root=parquet_root
        )
        graph = _graph_from_input(graph_input, directed=False)
        projection_graph = graph
        directed_edges = _undirected_edges(graph)
        undirected_edges = directed_edges
        directed = False
        base_scope = ModuleScope.from_tag(tag, results_root=results_root)
        scope = replace(base_scope, graph_type="undirected")
        graph_scope_label = "全量无向 Facebook 好友图"
    else:
        directed_input = load_graph(
            tag, view=GRAPH_VIEW_DIRECTED, parquet_root=parquet_root
        )
        projection_input = load_graph(
            tag,
            view=GRAPH_VIEW_UNDIRECTED_PROJECTION,
            parquet_root=parquet_root,
        )
        graph = _graph_from_input(directed_input, directed=True)
        projection_graph = _graph_from_input(
            projection_input, directed=False
        )
        directed_edges = _directed_edges(graph)
        undirected_edges = _undirected_edges(projection_graph)
        directed = True
        scope = ModuleScope(
            dataset="livejournal",
            tag=tag,
            graph_scope="sample",
            graph_type="directed_and_undirected_projection",
            sample_frac=0.01,
            sample_mode="edge",
        )
        graph_scope_label = "LiveJournal 1% 边抽样（livejournal_e1）"

    clustering = triangle_and_clustering(projection_graph)
    if directed:
        assortativity = directed_degree_assortativity(graph)
        reciprocity = reciprocity_metrics(directed_edges)
    else:
        assortativity = undirected_degree_assortativity(graph)
        reciprocity = {
            "status": "not_applicable",
            "reason": "Facebook 为无向图，互惠率不适用",
        }

    labels, community_source = get_community_labels(
        tag,
        projection_graph,
        parquet_root,
        results_root,
        louvain_seed=louvain_seed,
    )
    community_summary, community_rows, cross_pair_rows = (
        community_connection_metrics(
            projection_graph.nodes,
            labels=labels,
            directed_edges=directed_edges,
            undirected_edges=undirected_edges,
            directed=directed,
            top_communities=top_communities,
            top_cross_edge_pairs=top_cross_edge_pairs,
        )
    )
    path_summary, path_rows = shortest_path_samples(
        graph,
        landmark_count=landmark_count,
        landmark_seed=landmark_seed,
    )
    degree_rows = _degree_bins(clustering["local_clustering"], projection_graph)

    module_dir = _output_path(results_root)
    scope_name = "full" if not directed else "1%"
    for frame in (community_rows, cross_pair_rows, path_rows, degree_rows):
        for row in frame:
            row.update({
                "dataset": "livejournal" if directed else "facebook",
                "tag": tag,
                "scope": scope_name,
            })
    community_frame = pd.DataFrame(community_rows)
    cross_frame = pd.DataFrame(cross_pair_rows)
    path_frame = pd.DataFrame(path_rows)
    degree_frame = pd.DataFrame(degree_rows)
    community_path = write_csv_file(
        module_dir / ("%s_community_density.csv" % tag),
        community_frame,
    )
    cross_path = write_csv_file(
        module_dir / ("%s_cross_community_edges.csv" % tag),
        cross_frame,
    )
    path_path = write_csv_file(
        module_dir / ("%s_path_samples.csv" % tag),
        path_frame,
    )
    degree_path = write_csv_file(
        module_dir / ("%s_clustering_by_degree.csv" % tag),
        degree_frame,
    )

    node_frame = _node_metrics_frame(
        tag=tag,
        scope=scope,
        graph=graph,
        projection_graph=projection_graph,
        local_clustering=clustering["local_clustering"],
        triangle_participation=clustering["triangle_participation"],
        labels=labels,
        directed=directed,
    )
    derived_path = write_parquet_part(
        assignments_dir(
            tag, "aggregation_node_metrics", root=derived_root
        ),
        node_frame,
    )
    logical_derived = (
        "data/parquet/_derived/%s/ads/aggregation_node_metrics/%s"
        % (tag, derived_path.name)
    )

    triangle_mode = (
        "exact_full"
        if not directed
        else "exact_within_1pct_edge_sample_not_full_estimate"
    )
    scope_text = (
        graph_scope_label
        if not directed
        else "LiveJournal 1% 边抽样（livejournal_e1），不代表全图"
    )
    metrics = {
        "triangles": _metric(
            status="available",
            value={
                "triangle_count": clustering["triangle_count"],
                "measurement_mode": triangle_mode,
            },
            scope=scope_text,
            formula="triangle_count = 无向三角形总数；sum(triangle_participation)/3",
            explanation=(
                "三角形是三个节点两两相连的结构；Facebook 为全量精确值，"
                "LiveJournal 为 1% 样本无向投影内精确值，不是全图估计"
            ),
            social_meaning=(
                "三角形代表三人关系闭合，是 friends-of-friends 关系重叠最直接的证据"
            ),
            method="networkx.triangles",
        ),
        "clustering": _metric(
            status="available",
            value={
                "average_local_clustering": _round(
                    clustering["average_local_clustering"]
                ),
                "global_transitivity": _round(
                    clustering["global_transitivity"]
                ),
                "max_local_clustering": _round(
                    clustering["max_local_clustering"]
                ),
                "nodes_with_triangles": clustering["nodes_with_triangles"],
                "connected_triples": clustering["connected_triples"],
            },
            scope=scope_text,
            formula="C(v)=2*T(v)/(d(v)*(d(v)-1))；平均值为所有节点的算术平均，度<2记为0",
            explanation=(
                "局部聚类系数衡量一个节点的邻居之间互相连接的比例；"
                "全局传递率衡量连通三元组中形成三角形的比例"
            ),
            social_meaning=(
                "数值高表示好友关系更容易形成紧密小圈子；不能据此断言社区一定稳定"
            ),
            method="networkx.triangles + 固定公式",
        ),
        "degree_assortativity": _metric(
            status=(
                "available"
                if assortativity["value"] is not None
                else "unavailable_constant_degree"
            ),
            value=assortativity,
            scope=scope_text,
            formula=(
                "边端点度数的 Pearson 相关；LiveJournal 主指标使用总度数=入度+出度，"
                "补充指标使用 out_degree(src) 与 in_degree(dst)"
            ),
            explanation=(
                "正相关表示高度节点倾向连接高度节点，负相关表示高度节点倾向连接低度节点，0 表示线性不相关"
            ),
            social_meaning=(
                "它描述连接发生在相似度数节点之间还是高低度节点之间，不表示个体性格相似"
            ),
            method="边端点 Pearson correlation",
        ),
        "reciprocity": (
            _metric(
                status="available",
                value=reciprocity,
                scope=scope_text,
                formula=reciprocity["formula"],
                explanation=(
                    "互惠率表示有多少有向关注关系同时存在反向关系；"
                    "pair_share 的分母是去重后的无序节点对"
                ),
                social_meaning="互惠关系表示双向关注，与单向关注的效果不同",
                method="有序有向边集合反向匹配",
            )
            if directed
            else _metric(
                status="not_applicable",
                value=None,
                scope=scope_text,
                formula="无向图没有方向，不能定义 u→v 与 v→u",
                explanation="Facebook 好友关系是无向边，因此不计算互惠率",
                social_meaning="不适用",
                method="not_applicable",
            )
        ),
        "community_connections": _metric(
            status="available",
            value={
                **community_summary,
                "algorithm": community_source["algorithm"],
                "algorithm_source": community_source,
                "top_communities": len(community_rows),
            },
            scope=scope_text,
            formula=(
                "community_density = 社区内部边数 / 对应最大可能边数；"
                "cross_share = 两端社区不同的边 / 可确定归属的全部边"
            ),
            explanation=(
                "无向密度分母为 n(n-1)/2；有向密度分母为 n(n-1)。"
                "跨社区比例保留 LiveJournal 有向边，同时另存无向投影口径"
            ),
            social_meaning=(
                "社区内密度描述圈子内部连接紧密程度，跨社区比例描述关系跨圈子的程度"
            ),
            method="Louvain/Facebook；LPA/LiveJournal 1% 样本",
        ),
        "shortest_paths": _metric(
            status="available",
            value=path_summary,
            scope=scope_text,
            formula=(
                "固定种子从最大分量选地标；对每个地标做 BFS；"
                "reachable_fraction = 可达节点数/全图节点数；"
                "finite_path_mean 只统计实际可达的非自身节点"
            ),
            explanation=(
                "断图上的不可达路径不参与平均，并单独报告不可达节点和可连通比例"
            ),
            social_meaning=(
                "反映关系链从一个节点向外延伸能覆盖多远；它受抽样、方向和图连通性影响"
            ),
            method="固定地标 BFS",
        ),
    }

    checks = {
        "node_count_matches": len(labels) == int(graph.number_of_nodes()),
        "community_size_sum_matches_nodes": (
            sum(Counter(labels.values()).values()) == len(labels)
        ),
        "triangle_total_consistent": (
            sum(clustering["triangle_participation"].values())
            == 3 * clustering["triangle_count"]
        ),
        "community_edges_partition_all_edges": (
            community_summary["undirected_internal_edges"]
            + community_summary["undirected_cross_community_edges"]
            == len(undirected_edges)
            and (
                not directed
                or community_summary["directed_internal_edges"]
                + community_summary["directed_cross_community_edges"]
                == len(directed_edges)
            )
        ),
        "local_clustering_in_unit_interval": all(
            0.0 <= float(value) <= 1.0
            for value in clustering["local_clustering"].values()
        ),
    }
    checks["all_passed"] = all(checks.values())
    if not checks["all_passed"]:
        raise ValueError("模块 4 一致性检查失败：%s" % checks)

    result = {
        "metrics": metrics,
        "checks": checks,
        "community_source": community_source,
        "files": {
            "summary": "results/aggregation/%s_summary.json" % tag,
            "community_density_top": (
                "results/" + community_path.relative_to(results_root).as_posix()
            ),
            "cross_community_edges_top": (
                "results/" + cross_path.relative_to(results_root).as_posix()
            ),
            "path_samples": (
                "results/" + path_path.relative_to(results_root).as_posix()
            ),
            "clustering_by_degree": (
                "results/" + degree_path.relative_to(results_root).as_posix()
            ),
            "node_metrics_parquet": logical_derived,
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    parameters = {
        "algorithm_version": ALGORITHM_VERSION,
        "triangle_mode": triangle_mode,
        "clustering_mode": triangle_mode,
        "degree_assortativity_livejournal": (
            "in_degree + out_degree at edge endpoints"
            if directed
            else "undirected_degree at edge endpoints"
        ),
        "landmark_count": int(landmark_count),
        "landmark_seed": int(landmark_seed),
        "louvain_seed": int(louvain_seed),
        "top_communities": int(top_communities),
        "top_cross_edge_pairs": int(top_cross_edge_pairs),
        "randomized_sampling": (
            "固定种子地标来源；Facebook Louvain seed=%d"
            % int(louvain_seed)
            if not directed
            else "landmark_seed=%d；DWD 1%% 边样本由固定 Spark 哈希规则生成"
            % int(landmark_seed)
        ),
    }
    input_info = {
        "graph_scope_label": graph_scope_label,
        "nodes": int(graph.number_of_nodes()),
        "projection_edges": int(projection_graph.number_of_edges()),
        "directed_edges": len(directed_edges) if directed else None,
        "undirected_edges": len(undirected_edges),
        "community_labels": community_source,
    }
    if directed:
        input_info["directed_clean_input"] = directed_input.input_info
        input_info["undirected_projection_input"] = projection_input.input_info
    else:
        input_info["undirected_clean_input"] = graph_input.input_info

    limitations = [
        "聚类系数高只表示邻居之间连接更密，不代表社区划分一定稳定或具有真实兴趣含义。",
        "最短路径基于固定地标抽样，不是全节点全源最短路径；不可达节点不进入路径均值。",
    ]
    if directed:
        limitations.insert(
            0,
            "LiveJournal 结果仅来自 1% 边抽样（livejournal_e1）；"
            "三角形与聚类是该样本无向投影内精确值，不能外推为全图估计。",
        )
        limitations.insert(
            1,
            "LiveJournal 互惠率与同配性使用有向边；社区密度同时保存有向和无向投影口径。",
        )
        limitations.insert(
            2,
            "社区连接边统计使用公共清理后的边表：已删除 5,206 条自环，"
            "有向边分母为 684,659；旧 LPA 汇总若使用 689,865 条原始边作分母，"
            "两者不能直接混写。",
        )
    else:
        limitations.insert(
            0,
            "Facebook 三角形、聚类、同配和社区连接均为全量无向图精确计算。",
        )

    _, payload = write_module_summary(
        module=MODULE,
        tag=tag,
        scope=scope,
        parameters=parameters,
        input_info=input_info,
        result=result,
        limitations=limitations,
        script="src/network_lab/aggregation.py",
        root=results_root,
    )
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="模块 4：社交关系聚集特征"
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "facebook", "livejournal_e1"],
        default="all",
    )
    parser.add_argument("--data-root", default=str(PARQUET_ROOT))
    parser.add_argument("--results-root", default=str(RESULTS_ROOT))
    parser.add_argument(
        "--derived-root",
        default=str(DERIVED_PARQUET_ROOT),
    )
    parser.add_argument("--landmark-count", type=int, default=LANDMARK_COUNT)
    parser.add_argument("--landmark-seed", type=int, default=LANDMARK_SEED)
    parser.add_argument("--louvain-seed", type=int, default=LOUVAIN_SEED)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    datasets = (
        ["facebook", "livejournal_e1"]
        if args.dataset == "all"
        else [args.dataset]
    )
    for tag in datasets:
        print("===== 模块 4：%s =====" % tag)
        payload = run_dataset(
            tag,
            parquet_root=Path(args.data_root),
            results_root=Path(args.results_root),
            derived_root=Path(args.derived_root),
            landmark_count=args.landmark_count,
            landmark_seed=args.landmark_seed,
            louvain_seed=args.louvain_seed,
        )
        metrics = payload["result"]["metrics"]
        print(
            "  节点 %d，边 %d，三角形 %d，平均聚类 %.6f，同配 %s"
            % (
                payload["input"]["nodes"],
                payload["input"]["undirected_edges"],
                metrics["triangles"]["value"]["triangle_count"],
                metrics["clustering"]["value"]["average_local_clustering"],
                metrics["degree_assortativity"]["value"]["value"],
            )
        )
        if tag == "livejournal_e1":
            print(
                "  互惠率 %.6f，跨社区有向边比例 %.6f"
                % (
                    metrics["reciprocity"]["value"]["rate"],
                    metrics["community_connections"]["value"][
                        "directed_cross_community_share"
                    ],
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
