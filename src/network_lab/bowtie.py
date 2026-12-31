# -*- coding: utf-8 -*-
"""Module 1: directed bow-tie decomposition for LiveJournal follow graphs."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab.framework import (  # noqa: E402
    ModuleScope,
    PARQUET_ROOT,
    RESULTS_ROOT,
    assignments_dir,
    write_csv_file,
    write_module_summary,
    write_parquet_part,
)


REGION_ORDER = (
    "in",
    "core",
    "out",
    "tubes",
    "tendrils",
    "disconnected",
)
REGION_LABELS = {
    "in": "IN 上游",
    "core": "SCC 强连通核心",
    "out": "OUT 下游",
    "tubes": "Tubes 管状区域",
    "tendrils": "Tendrils 触须区域",
    "disconnected": "Disconnected 断开区域",
}
DEFAULT_MAX_EDGES = 2_000_000


@dataclass(frozen=True)
class BowtieAnalysis:
    assignments: pd.DataFrame
    regions: pd.DataFrame
    flows: pd.DataFrame
    top_sccs: pd.DataFrame
    main_scc: dict
    scc_count: int
    directed_edges: int
    global_reciprocity: float


def _normalise_inputs(nodes, edges) -> tuple[list[int], pd.DataFrame]:
    node_values = sorted({int(value) for value in nodes})
    if not node_values:
        raise ValueError("领结分析至少需要一个节点")

    if isinstance(edges, pd.DataFrame):
        frame = edges.reindex(columns=["src", "dst"]).copy()
        if frame.columns.tolist() != ["src", "dst"]:
            raise ValueError("边表必须包含 src 和 dst")
        try:
            frame["src"] = pd.to_numeric(frame["src"], errors="raise").astype("int64")
            frame["dst"] = pd.to_numeric(frame["dst"], errors="raise").astype("int64")
        except (TypeError, ValueError) as exc:
            raise ValueError("边的 src/dst 必须是整数") from exc
    else:
        rows = list(edges)
        frame = pd.DataFrame(rows, columns=["src", "dst"])
        if frame.empty:
            frame = frame.astype({"src": "int64", "dst": "int64"})
        else:
            frame["src"] = frame["src"].astype("int64")
            frame["dst"] = frame["dst"].astype("int64")

    frame = frame.loc[frame["src"] != frame["dst"]]
    frame = frame.drop_duplicates(["src", "dst"])
    if not frame.empty:
        frame = frame.sort_values(["src", "dst"]).reset_index(drop=True)
        unknown = (
            set(frame["src"].astype(int).tolist())
            | set(frame["dst"].astype(int).tolist())
        ) - set(node_values)
        if unknown:
            sample = sorted(unknown)[:5]
            raise ValueError(f"边引用未声明节点，例如：{sample}")
    return node_values, frame


def _reachable(
    graph: nx.DiGraph,
    seeds,
    *,
    reverse: bool = False,
) -> set[int]:
    adjacency = graph.pred if reverse else graph.adj
    visited = {int(node) for node in seeds}
    stack = list(visited)
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            neighbor = int(neighbor)
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    return visited


def analyze_bowtie(nodes, edges) -> BowtieAnalysis:
    """Compute one exclusive six-region bow-tie partition.

    Region priority follows the team contract:
    core, IN, OUT, Tubes, Tendrils, Disconnected.
    """
    node_values, edge_frame = _normalise_inputs(nodes, edges)
    graph = nx.DiGraph()
    graph.add_nodes_from(node_values)
    if not edge_frame.empty:
        graph.add_edges_from(
            edge_frame[["src", "dst"]].itertuples(index=False, name=None)
        )

    components = list(nx.strongly_connected_components(graph))
    node_to_scc: dict[int, int] = {}
    scc_sizes: Counter[int] = Counter()
    for component in components:
        scc_id = min(int(node) for node in component)
        scc_sizes[scc_id] = len(component)
        for node in component:
            node_to_scc[int(node)] = scc_id
    del components

    scc_internal_edges: Counter[int] = Counter()
    if not edge_frame.empty:
        for src, dst in edge_frame[["src", "dst"]].itertuples(index=False, name=None):
            src = int(src)
            dst = int(dst)
            source_scc = node_to_scc[src]
            if source_scc == node_to_scc[dst]:
                scc_internal_edges[source_scc] += 1

    main_scc_id = min(
        scc_sizes,
        key=lambda item: (
            -scc_sizes[item],
            -scc_internal_edges[item],
            item,
        ),
    )
    core_nodes = {
        node for node, scc_id in node_to_scc.items() if scc_id == main_scc_id
    }

    # Any node in the main SCC can act as a representative seed.
    can_reach_core = _reachable(graph, {main_scc_id}, reverse=True)
    reachable_from_core = _reachable(graph, {main_scc_id})
    in_nodes = can_reach_core - core_nodes
    out_nodes = reachable_from_core - core_nodes

    all_nodes = set(node_values)
    remaining = all_nodes - core_nodes - in_nodes - out_nodes
    reachable_from_in = _reachable(graph, in_nodes) if in_nodes else set()
    can_reach_out = _reachable(graph, out_nodes, reverse=True) if out_nodes else set()
    tubes = remaining & reachable_from_in & can_reach_out
    tendrils = remaining & (reachable_from_in ^ can_reach_out)
    disconnected = remaining - tubes - tendrils

    named_regions = {
        "core": core_nodes,
        "in": in_nodes,
        "out": out_nodes,
        "tubes": tubes,
        "tendrils": tendrils,
        "disconnected": disconnected,
    }
    assigned_sets = [values for values in named_regions.values()]
    if sum(len(values) for values in assigned_sets) != len(all_nodes):
        raise AssertionError("领结区域存在重叠或遗漏")

    region_by_node = {
        node: region
        for region, values in named_regions.items()
        for node in values
    }

    assignments = pd.DataFrame(
        {
            "node_id": node_values,
            "scc_id": [node_to_scc[node] for node in node_values],
            "region": [region_by_node[node] for node in node_values],
        }
    )

    flow_counts: Counter[tuple[str, str]] = Counter()
    if not edge_frame.empty:
        for src, dst in edge_frame[["src", "dst"]].itertuples(index=False, name=None):
            flow_counts[(region_by_node[int(src)], region_by_node[int(dst)])] += 1
    flow_rows = [
        {
            "source_region": source,
            "target_region": target,
            "edge_count": int(flow_counts[(source, target)]),
        }
        for source in REGION_ORDER
        for target in REGION_ORDER
    ]
    flows = pd.DataFrame(flow_rows)

    in_degree_sums: Counter[str] = Counter()
    out_degree_sums: Counter[str] = Counter()
    for node in node_values:
        region = region_by_node[node]
        in_degree_sums[region] += int(graph.in_degree(node))
        out_degree_sums[region] += int(graph.out_degree(node))

    reciprocal_pairs_by_region: Counter[str] = Counter()
    reciprocal_pairs_total = 0
    if not edge_frame.empty:
        for src, dst in edge_frame[["src", "dst"]].itertuples(index=False, name=None):
            src = int(src)
            dst = int(dst)
            if src < dst and graph.has_edge(dst, src):
                reciprocal_pairs_total += 1
                source_region = region_by_node[src]
                if source_region == region_by_node[dst]:
                    reciprocal_pairs_by_region[source_region] += 1

    node_total = len(node_values)
    region_rows = []
    for region in REGION_ORDER:
        size = len(named_regions[region])
        internal_edges = int(flow_counts[(region, region)])
        reciprocal_edges = 2 * reciprocal_pairs_by_region[region]
        reciprocity = (
            reciprocal_edges / internal_edges if internal_edges else 0.0
        )
        region_rows.append(
            {
                "region": region,
                "label": REGION_LABELS[region],
                "node_count": size,
                "node_ratio": round(size / node_total, 8) if node_total else 0.0,
                "internal_directed_edges": internal_edges,
                "reciprocal_relation_pairs": reciprocal_pairs_by_region[region],
                "reciprocity_rate": round(reciprocity, 8),
                "avg_in_degree": round(
                    in_degree_sums[region] / size, 6
                ) if size else 0.0,
                "avg_out_degree": round(
                    out_degree_sums[region] / size, 6
                ) if size else 0.0,
            }
        )
    regions = pd.DataFrame(region_rows)

    top_sccs = pd.DataFrame(
        [
            {
                "scc_id": scc_id,
                "node_count": int(size),
                "internal_directed_edges": int(scc_internal_edges[scc_id]),
                "is_main_scc": scc_id == main_scc_id,
            }
            for scc_id, size in sorted(
                scc_sizes.items(),
                key=lambda item: (
                    -item[1],
                    -scc_internal_edges[item[0]],
                    item[0],
                ),
            )
        ]
    )

    directed_edges = int(len(edge_frame))
    global_reciprocity = (
        2 * reciprocal_pairs_total / directed_edges
        if directed_edges
        else 0.0
    )
    main_scc = {
        "scc_id": int(main_scc_id),
        "node_count": int(scc_sizes[main_scc_id]),
        "node_ratio": round(scc_sizes[main_scc_id] / node_total, 8),
        "internal_directed_edges": int(scc_internal_edges[main_scc_id]),
        "selection_rule": "最大节点数；并列比较内部有向边数；再比较最小节点 ID",
    }
    return BowtieAnalysis(
        assignments=assignments,
        regions=regions,
        flows=flows,
        top_sccs=top_sccs,
        main_scc=main_scc,
        scc_count=int(len(scc_sizes)),
        directed_edges=directed_edges,
        global_reciprocity=round(global_reciprocity, 8),
    )


def _declared_edge_count(tag: str, results_root: Path) -> int:
    summary_path = Path(results_root) / f"{tag}_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    value = payload.get("edges")
    if value is None:
        raise ValueError(f"输入范围说明缺少 edges：{summary_path}")
    return int(value)


def read_directed_parquet(
    tag: str,
    *,
    parquet_root: Path = PARQUET_ROOT,
    max_edges: int = DEFAULT_MAX_EDGES,
) -> tuple[list[int], pd.DataFrame, dict]:
    edges_path = Path(parquet_root) / tag / "edges"
    vertices_path = Path(parquet_root) / tag / "vertices"
    if not edges_path.exists():
        raise FileNotFoundError(f"找不到边表：{edges_path}")
    if not vertices_path.exists():
        raise FileNotFoundError(f"找不到顶点表：{vertices_path}")

    edge_table = pq.read_table(edges_path, columns=["src", "dst"])
    raw_edges = int(edge_table.num_rows)
    if raw_edges > int(max_edges):
        raise RuntimeError(
            f"输入 {tag} 有 {raw_edges:,} 条边，超过本机精确路径上限 {max_edges:,}。"
            "请改用 livejournal_e1；本脚本不会静默缩小输入。"
        )
    raw_frame = edge_table.to_pandas()
    raw_frame["src"] = pd.to_numeric(raw_frame["src"], errors="raise").astype("int64")
    raw_frame["dst"] = pd.to_numeric(raw_frame["dst"], errors="raise").astype("int64")
    unique_edges = raw_frame.drop_duplicates(["src", "dst"])
    duplicates_removed = raw_edges - int(len(unique_edges))
    self_loops_removed = int((unique_edges["src"] == unique_edges["dst"]).sum())
    simple_edges = unique_edges.loc[
        unique_edges["src"] != unique_edges["dst"]
    ].sort_values(["src", "dst"]).reset_index(drop=True)

    vertex_table = pq.read_table(vertices_path, columns=["id"])
    vertex_ids = pd.to_numeric(
        vertex_table.to_pandas()["id"],
        errors="raise",
    ).astype("int64").to_numpy()
    endpoint_ids = np.concatenate(
        [
            simple_edges["src"].to_numpy(dtype="int64"),
            simple_edges["dst"].to_numpy(dtype="int64"),
        ]
    )
    node_values = np.unique(np.concatenate([vertex_ids, endpoint_ids])).tolist()
    input_info = {
        "raw_directed_edge_rows": raw_edges,
        "duplicate_directed_edges_removed": duplicates_removed,
        "self_loops_removed": self_loops_removed,
        "simple_directed_edges_after_cleaning": int(len(simple_edges)),
        "vertices": int(len(node_values)),
        "missing_endpoint_nodes_added": int(
            len(np.unique(endpoint_ids)) - len(np.intersect1d(vertex_ids, endpoint_ids))
        ),
    }
    return node_values, simple_edges, input_info


def run_bowtie(
    *,
    tag: str = "livejournal_e1",
    results_root: Path = RESULTS_ROOT,
    parquet_root: Path = PARQUET_ROOT,
    max_edges: int = DEFAULT_MAX_EDGES,
    generated_at_utc: str | None = None,
) -> tuple[Path, dict]:
    started = time.perf_counter()
    scope = ModuleScope.from_tag(tag, results_root=results_root)
    if scope.graph_type != "directed":
        raise ValueError(f"模块 1 只接受有向图，{tag} 的类型为 {scope.graph_type}")

    declared_edges = _declared_edge_count(tag, results_root)
    if declared_edges > int(max_edges):
        raise RuntimeError(
            f"输入 {tag} 有 {declared_edges:,} 条边，超过本机精确路径上限 "
            f"{max_edges:,}。请使用 livejournal_e1，或在后续接入分布式 SCC 引擎。"
        )

    nodes, edges, input_info = read_directed_parquet(
        tag,
        parquet_root=parquet_root,
        max_edges=max_edges,
    )
    analysis = analyze_bowtie(nodes, edges)

    output_root = Path(results_root) / "bowtie"
    regions_path = write_csv_file(
        output_root / f"{tag}_regions.csv",
        analysis.regions,
    )
    flows_path = write_csv_file(
        output_root / f"{tag}_flows.csv",
        analysis.flows,
    )
    top_sccs_path = write_csv_file(
        output_root / f"{tag}_top_sccs.csv",
        analysis.top_sccs.head(20),
    )
    assignment_part = write_parquet_part(
        assignments_dir(
            tag,
            "bowtie_assignments",
            root=Path(parquet_root) / "_derived",
        ),
        analysis.assignments,
    )

    partition_sum = int(analysis.regions["node_count"].sum())
    result = {
        "main_scc": analysis.main_scc,
        "scc_count": analysis.scc_count,
        "directed_edges": analysis.directed_edges,
        "global_reciprocity_rate": analysis.global_reciprocity,
        "regions": analysis.regions.to_dict(orient="records"),
        "flows": analysis.flows.to_dict(orient="records"),
        "top_sccs": analysis.top_sccs.head(10).to_dict(orient="records"),
        "checks": {
            "partition_node_sum": partition_sum,
            "matches_input_nodes": partition_sum == len(nodes),
            "region_count": len(analysis.regions),
        },
        "files": {
            "summary": f"results/bowtie/{tag}_summary.json",
            "regions": f"results/bowtie/{tag}_regions.csv",
            "flows": f"results/bowtie/{tag}_flows.csv",
            "top_sccs": f"results/bowtie/{tag}_top_sccs.csv",
            "assignments": (
                f"data/parquet/_derived/{tag}/ads/bowtie_assignments/"
                f"{assignment_part.name}"
            ),
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    limitations = [
        "跨区域连接仅表示有向结构连接，不代表平台真实信息转发。",
        "主核心采用最大 SCC；其他区域的结论受当前输入图范围限制。",
    ]
    if scope.graph_scope == "sample":
        limitations.insert(
            0,
            f"当前结果来自 {scope.tag} 的抽样图，不能外推为 LiveJournal 全图结论。",
        )
    else:
        limitations.insert(
            0,
            "全量结果仅适用于当前脚本采用的去重、去自环和主 SCC 规则。",
        )

    summary_path, payload = write_module_summary(
        module="bowtie",
        tag=tag,
        scope=scope,
        parameters={
            "engine": "networkx",
            "max_edges": int(max_edges),
            "self_loops": "removed",
            "duplicate_edges": "removed",
            "region_priority": list(REGION_ORDER),
            "main_scc_rule": (
                "maximum node count; then internal directed edge count; "
                "then minimum node id"
            ),
        },
        input_info=input_info,
        result=result,
        limitations=limitations,
        script="src/network_lab/bowtie.py",
        root=results_root,
        generated_at_utc=generated_at_utc,
    )
    return summary_path, payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="计算 LiveJournal 有向领结结构")
    parser.add_argument(
        "--dataset",
        default="livejournal_e1",
        help="清理后的有向图 tag，默认 livejournal_e1",
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=DEFAULT_MAX_EDGES,
        help="本机 NetworkX 精确路径允许的最大输入边数",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path, payload = run_bowtie(
        tag=args.dataset,
        max_edges=args.max_edges,
    )
    regions = {
        item["region"]: item["node_count"]
        for item in payload["result"]["regions"]
    }
    print(f"已写出：{path}")
    print("节点分区：" + "，".join(
        f"{REGION_LABELS[key]}={regions[key]:,}"
        for key in REGION_ORDER
    ))
    print(
        "主 SCC：{:,} 个节点；全局互惠率：{:.2%}".format(
            payload["result"]["main_scc"]["node_count"],
            payload["result"]["global_reciprocity_rate"],
        )
    )


if __name__ == "__main__":
    main()
