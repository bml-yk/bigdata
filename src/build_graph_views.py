# -*- coding: utf-8 -*-
"""Build browser-ready social-network views for the dashboard.

The builder is the only writer of ``results/graph_views``. It reads source
edges and optional node-level analysis Parquet tables, selects deterministic
bounded views, computes offline layouts, and writes version 1.0 JSON assets.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import PARQUET, PROJECT_ROOT, RAW, RESULTS


SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT = RESULTS / "graph_views"
FACEBOOK_DIR = RAW / "facebook" / "facebook"
FACEBOOK_EGOS = (0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980)
DEFAULT_EGO = 698


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_parquet_if_present(directory: Path, columns: list[str]) -> pd.DataFrame:
    files = sorted(directory.glob("*.parquet")) if directory.is_dir() else []
    if not files:
        return pd.DataFrame(columns=columns)
    frames = [pq.read_table(str(path), columns=columns).to_pandas() for path in files]
    return pd.concat(frames, ignore_index=True)


def _read_facebook_ego(ego: int) -> nx.Graph:
    path = FACEBOOK_DIR / f"{ego}.edges"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 Facebook ego 边文件：{path}")
    edges = np.loadtxt(path, dtype=np.int64)
    if edges.ndim == 1:
        edges = edges.reshape(1, -1)
    graph = nx.Graph()
    graph.add_edges_from((int(src), int(dst)) for src, dst in edges if src != dst)
    return graph


def _read_circle_lines(ego: int) -> list[tuple[str, list[int]]]:
    path = FACEBOOK_DIR / f"{ego}.circles"
    if not path.is_file():
        return []
    circles: list[tuple[str, list[int]]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        tokens = line.split()
        if not tokens:
            continue
        circle_id = tokens[0] if tokens[0].startswith("circle") else f"circle{index}"
        members = [
            int(token)
            for token in tokens[1:]
            if token.isdigit() or (token.startswith("-") and token[1:].isdigit())
        ]
        if members:
            circles.append((circle_id, members))
    return circles


def _select_connected_view(
    graph: nx.Graph,
    focus,
    max_nodes: int,
    max_edges: int,
) -> tuple[nx.Graph, bool]:
    """Keep a complete graph when it fits, otherwise grow from focus.

    Neighbors are considered by descending graph degree and then node ID. A
    candidate is added only when every edge to the current selection fits
    under the edge cap, so the resulting view remains connected.
    """
    if graph.number_of_nodes() <= max_nodes and graph.number_of_edges() <= max_edges:
        return graph.copy(), False
    if focus not in graph:
        focus = min(graph, key=lambda node: (-graph.degree(node), node))

    selected = {focus}
    queue = deque([focus])
    selected_edges = 0
    while queue and len(selected) < max_nodes:
        current = queue.popleft()
        candidates = sorted(
            (node for node in graph.neighbors(current) if node not in selected),
            key=lambda node: (-graph.degree(node), node),
        )
        for candidate in candidates:
            if len(selected) >= max_nodes:
                break
            added_edges = sum(1 for neighbor in graph.neighbors(candidate) if neighbor in selected)
            if selected_edges + added_edges <= max_edges:
                selected.add(candidate)
                selected_edges += added_edges
                queue.append(candidate)
    return graph.subgraph(selected).copy(), True


def _select_livejournal_view(
    edges: pd.DataFrame,
    max_nodes: int,
    max_edges: int,
) -> tuple[nx.Graph, list[tuple[int, int]], int, dict]:
    """Select a connected local view from the 1% LiveJournal sample."""
    graph = nx.Graph()
    graph.add_edges_from(
        (int(node), int(other))
        for node, other in edges[["src", "dst"]].itertuples(index=False, name=None)
        if node != other
    )
    if graph.number_of_nodes() == 0:
        raise ValueError("LiveJournal 边表为空，无法生成展示视图")

    components = nx.connected_components(graph)
    largest = max(components, key=lambda item: (len(item), -min(item)))
    focus = min(largest, key=lambda node: (-graph.degree(node), node))
    view_graph, visual_sample = _select_connected_view(
        graph, focus, max_nodes=max_nodes, max_edges=max_edges
    )
    selected = set(int(node) for node in view_graph)
    directed = edges[edges["src"].isin(selected) & edges["dst"].isin(selected)]
    directed = (
        directed[directed["src"] != directed["dst"]]
        .drop_duplicates(["src", "dst"])
        .sort_values(["src", "dst"])
    )
    directed_edges = [
        (int(src), int(dst))
        for src, dst in directed[["src", "dst"]].itertuples(index=False, name=None)
    ]
    metadata = {
        "largest_sample_component_nodes": int(len(largest)),
        "sample_nodes": int(graph.number_of_nodes()),
        "sample_edges": int(graph.number_of_edges()),
        "focus_sample_degree": int(graph.degree(focus)),
        "visual_sample": bool(visual_sample),
    }
    return view_graph, directed_edges, int(focus), metadata


def _normalized_layout(graph: nx.Graph, seed: int, iterations: int) -> tuple[dict, dict]:
    raw = nx.spring_layout(graph, seed=seed, iterations=iterations)
    values = np.asarray(list(raw.values()), dtype=float)
    centers = (values.min(axis=0) + values.max(axis=0)) / 2
    half_widths = np.maximum((values.max(axis=0) - values.min(axis=0)) / 2, 1e-9)
    layout = {}
    for node, point in raw.items():
        normalized = (np.asarray(point, dtype=float) - centers) / half_widths
        layout[int(node)] = (
            round(float(normalized[0]), 6),
            round(float(normalized[1]), 6),
        )
    metadata = {
        "engine": "networkx.spring_layout",
        "seed": int(seed),
        "iterations": int(iterations),
        "coordinates": "normalized",
    }
    return layout, metadata


def _optional_assignment_map(
    directory: Path,
    selected_nodes: Iterable[int],
    *,
    ego: int | None = None,
) -> dict[int, str]:
    selected = set(int(node) for node in selected_nodes)
    columns = ["node_id", "group_id"] + (["ego"] if ego is not None else [])
    frame = _read_parquet_if_present(directory, columns)
    if frame.empty:
        return {}
    if ego is not None:
        frame = frame[frame["ego"].astype(int) == int(ego)]
    frame = frame[frame["node_id"].astype(int).isin(selected)]
    return {
        int(node): str(group)
        for node, group in frame[["node_id", "group_id"]].itertuples(index=False, name=None)
    }


def _optional_numeric_map(
    directory: Path,
    selected_nodes: Iterable[int],
    value_column: str,
) -> dict[int, float]:
    selected = set(int(node) for node in selected_nodes)
    frame = _read_parquet_if_present(directory, ["node_id", value_column])
    if frame.empty:
        return {}
    frame = frame[frame["node_id"].astype(int).isin(selected)]
    return {
        int(node): float(value)
        for node, value in frame[["node_id", value_column]].itertuples(index=False, name=None)
        if pd.notna(value) and math.isfinite(float(value))
    }


def _grouping(
    grouping_id: str,
    name: str,
    kind: str,
    membership: dict[int, str],
    selected_nodes: Iterable[int],
) -> dict:
    counts = Counter(
        membership[int(node)]
        for node in selected_nodes
        if int(node) in membership
    )
    groups = [
        {"id": group_id, "label": group_id, "size": int(size)}
        for group_id, size in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "id": grouping_id,
        "name": name,
        "kind": kind,
        "groups": groups,
    }


def _scope(
    *,
    tag: str,
    scope: str,
    visual_sample: bool,
    selection: str,
    sample_frac: float | None = None,
    sample_mode: str | None = None,
    ego: int | None = None,
) -> dict:
    payload = {
        "tag": tag,
        "scope": scope,
        "visual_sample": bool(visual_sample),
        "selection": selection,
    }
    if sample_frac is not None:
        payload["sample_frac"] = sample_frac
    if sample_mode is not None:
        payload["sample_mode"] = sample_mode
    if ego is not None:
        payload["ego"] = int(ego)
    return payload


def build_facebook_ego_view(
    ego: int,
    *,
    max_nodes: int,
    max_edges: int,
    seed: int,
    iterations: int,
) -> dict:
    source = _read_facebook_ego(ego)
    focus = ego if ego in source else min(source, key=lambda node: (-source.degree(node), node))
    graph, visual_sample = _select_connected_view(
        source, focus, max_nodes=max_nodes, max_edges=max_edges
    )
    selected_nodes = sorted(int(node) for node in graph)
    selected_set = set(selected_nodes)
    layout, layout_metadata = _normalized_layout(graph, seed=seed, iterations=iterations)

    circle_map: dict[int, list[str]] = {}
    all_circles: dict[str, list[int]] = {}
    for circle_id, members in _read_circle_lines(ego):
        all_circles[circle_id] = members
        for node in members:
            if node in selected_set:
                circle_map.setdefault(node, []).append(circle_id)
    for memberships in circle_map.values():
        memberships.sort()

    lou_vain = _optional_assignment_map(
        PARQUET
        / "facebook"
        / "ads"
        / "community_assignments"
        / "algorithm=louvain_ego",
        selected_nodes,
        ego=ego,
    )
    core_map = _optional_numeric_map(
        PARQUET / "facebook" / "ads" / "core_assignments",
        selected_nodes,
        "core_number",
    )
    pagerank_map = _optional_numeric_map(
        PARQUET / "facebook" / "ads" / "pagerank_scores",
        selected_nodes,
        "score",
    )

    groupings = [
        _grouping(
            "circle",
            "人工圈子",
            "overlapping",
            {node: circle for node, circles in circle_map.items() for circle in circles[:1]},
            selected_nodes,
        )
    ]
    # The grouping size for overlapping groups counts every membership.
    circle_counts = Counter(
        circle
        for node in selected_nodes
        for circle in circle_map.get(node, [])
    )
    groupings[0]["groups"] = [
        {"id": circle_id, "label": circle_id, "size": int(size)}
        for circle_id, size in sorted(
            circle_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    if lou_vain:
        groupings.insert(
            0,
            _grouping(
                "louvain_ego",
                "Louvain 检测社区",
                "partition",
                lou_vain,
                selected_nodes,
            ),
        )

    nodes = []
    for node in selected_nodes:
        memberships = {}
        if node in circle_map:
            memberships["circle"] = circle_map[node]
        if node in lou_vain:
            memberships["louvain_ego"] = lou_vain[node]
        attributes = {}
        if node in core_map:
            attributes["core_number"] = core_map[node]
        if node in pagerank_map:
            attributes["pagerank"] = pagerank_map[node]
        x, y = layout[node]
        nodes.append(
            {
                "id": f"facebook:{ego}:{node}",
                "source_id": str(node),
                "label": str(node),
                "kind": "person",
                "degree": int(graph.degree(node)),
                "is_focus": bool(node == focus),
                "memberships": memberships,
                "attributes": attributes,
                "x": x,
                "y": y,
            }
        )

    edges = [
        {
            "source": f"facebook:{ego}:{int(src)}",
            "target": f"facebook:{ego}:{int(dst)}",
            "weight": 1,
            "relation": "friend",
        }
        for src, dst in sorted(
            (tuple(sorted((int(src), int(dst)))) for src, dst in graph.edges()),
            key=lambda item: (item[0], item[1]),
        )
    ]
    if visual_sample:
        selection = (
            f"从 ego {ego} 开始，按邻居在原 ego 图中的度降序做确定性连通扩展；"
            f"上限 {max_nodes} 节点、{max_edges} 边"
        )
    else:
        selection = f"完整 ego {ego} 网络（原始边去重并删除自环后）"
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "facebook",
        "view_id": f"facebook_ego_{ego}",
        "view_kind": "node_network",
        "directed": False,
        "scope": _scope(
            tag="facebook",
            scope="full",
            visual_sample=visual_sample,
            selection=selection,
            sample_frac=1.0,
            ego=ego,
        ),
        "layout": layout_metadata,
        "groupings": groupings,
        "nodes": nodes,
        "edges": edges,
        "view_summary": {"nodes": len(nodes), "edges": len(edges)},
    }


def build_livejournal_view(
    *,
    max_nodes: int,
    max_edges: int,
    seed: int,
    iterations: int,
) -> dict:
    edges_path = PARQUET / "livejournal_e1" / "edges"
    files = sorted(edges_path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"找不到 {edges_path}；请先运行 LiveJournal 1% 清洗流程"
        )
    edge_table = pq.read_table(str(edges_path), columns=["src", "dst"]).to_pandas()
    edge_table["src"] = edge_table["src"].astype("int64")
    edge_table["dst"] = edge_table["dst"].astype("int64")
    graph, directed_edges, focus, metadata = _select_livejournal_view(
        edge_table, max_nodes=max_nodes, max_edges=max_edges
    )
    selected_nodes = sorted(int(node) for node in graph)
    selected_set = set(selected_nodes)
    layout, layout_metadata = _normalized_layout(graph, seed=seed, iterations=iterations)

    out_counts = Counter(src for src, _ in directed_edges)
    in_counts = Counter(dst for _, dst in directed_edges)
    lpa_map = _optional_assignment_map(
        PARQUET
        / "livejournal_e1"
        / "ads"
        / "community_assignments"
        / "algorithm=lpa",
        selected_nodes,
    )
    core_map = _optional_numeric_map(
        PARQUET / "livejournal_e1" / "ads" / "core_assignments",
        selected_nodes,
        "core_number",
    )
    pagerank_map = _optional_numeric_map(
        PARQUET / "livejournal_e1" / "ads" / "pagerank_scores",
        selected_nodes,
        "score",
    )
    groupings = []
    if lpa_map:
        groupings.append(
            _grouping(
                "lpa",
                "LPA 检测社区",
                "partition",
                lpa_map,
                selected_nodes,
            )
        )

    nodes = []
    for node in selected_nodes:
        memberships = {"lpa": lpa_map[node]} if node in lpa_map else {}
        attributes = {
            "in_degree": int(in_counts.get(node, 0)),
            "out_degree": int(out_counts.get(node, 0)),
        }
        if node == focus:
            attributes["sample_degree"] = int(metadata["focus_sample_degree"])
        if node in core_map:
            attributes["core_number"] = core_map[node]
        if node in pagerank_map:
            attributes["pagerank"] = pagerank_map[node]
        x, y = layout[node]
        nodes.append(
            {
                "id": f"livejournal:{node}",
                "source_id": str(node),
                "label": str(node),
                "kind": "person",
                # For directed views this is total incident degree in the view.
                "degree": int(in_counts.get(node, 0) + out_counts.get(node, 0)),
                "is_focus": bool(node == focus),
                "memberships": memberships,
                "attributes": attributes,
                "x": x,
                "y": y,
            }
        )
    edges = [
        {
            "source": f"livejournal:{src}",
            "target": f"livejournal:{dst}",
            "weight": 1,
            "relation": "follow",
        }
        for src, dst in directed_edges
        if src in selected_set and dst in selected_set
    ]
    selection = (
        f"在 livejournal_e1 最大弱连通分量中选取样度数最高的节点 {focus}，"
        f"按邻居度数降序做确定性连通扩展；上限 {max_nodes} 节点、{max_edges} 边；"
        f"保留入选节点间真实有向边"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "livejournal",
        "view_id": "livejournal_hub_neighborhood",
        "view_kind": "node_network",
        "directed": True,
        "scope": _scope(
            tag="livejournal_e1",
            scope="sample",
            visual_sample=True,
            selection=selection,
            sample_frac=0.01,
            sample_mode="edge",
        ),
        "layout": layout_metadata,
        "groupings": groupings,
        "nodes": nodes,
        "edges": edges,
        "view_summary": {"nodes": len(nodes), "edges": len(edges)},
    }


def _manifest_entry(view: dict, path: str, *, recommended: bool = False) -> dict:
    scope = view["scope"]
    manifest_scope = {
        "tag": scope["tag"],
        "scope": scope["scope"],
        "visual_sample": scope["visual_sample"],
    }
    for key in ("sample_frac", "sample_mode"):
        if key in scope:
            manifest_scope[key] = scope[key]
    return {
        "id": view["view_id"],
        "title": (
            f"ego {scope['ego']} 网络" if view["dataset"] == "facebook" else "LiveJournal 高连接局部网络"
        ),
        "path": path,
        "view_kind": view["view_kind"],
        "nodes": view["view_summary"]["nodes"],
        "edges": view["view_summary"]["edges"],
        "recommended": bool(recommended),
        "scope": manifest_scope,
    }


def build_dataset(
    dataset: str,
    output_root: Path,
    *,
    max_nodes: int,
    max_edges: int,
    seed: int,
    iterations: int,
) -> dict:
    dataset_dir = output_root / dataset
    if dataset == "facebook":
        entries = []
        views_written = []
        for ego in FACEBOOK_EGOS:
            view = build_facebook_ego_view(
                ego,
                max_nodes=max_nodes,
                max_edges=max_edges,
                seed=seed,
                iterations=iterations,
            )
            relative_path = f"egos/{ego}.json"
            _write_json(dataset_dir / relative_path, view)
            entries.append(
                _manifest_entry(
                    view,
                    relative_path,
                    recommended=(ego == DEFAULT_EGO),
                )
            )
            views_written.append(view["view_id"])
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "facebook",
            "graph_type": "undirected",
            "default_view": f"facebook_ego_{DEFAULT_EGO}",
            "views": entries,
        }
    elif dataset == "livejournal":
        view = build_livejournal_view(
            max_nodes=max_nodes,
            max_edges=max_edges,
            seed=seed,
            iterations=iterations,
        )
        relative_path = "local/hub_neighborhood.json"
        _write_json(dataset_dir / relative_path, view)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "livejournal",
            "graph_type": "directed",
            "default_view": view["view_id"],
            "views": [_manifest_entry(view, relative_path, recommended=True)],
        }
        views_written = [view["view_id"]]
    else:
        raise ValueError(f"不支持的数据集：{dataset}")

    _write_json(dataset_dir / "manifest.json", manifest)
    return {
        "dataset": dataset,
        "manifest": (
            dataset_dir / "manifest.json"
        ).resolve().relative_to(output_root.resolve()).as_posix(),
        "views": views_written,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成 A 负责的版本化网络图视图和 manifest"
    )
    parser.add_argument(
        "--dataset",
        choices=["facebook", "livejournal", "all"],
        default="all",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="输出根目录，默认 results/graph_views",
    )
    parser.add_argument("--max-nodes", type=int, default=220)
    parser.add_argument("--max-edges", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--iterations",
        type=int,
        default=12,
        help="spring layout 迭代次数；较低值兼顾可读性与重复生成速度",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_nodes < 2 or args.max_nodes > 500:
        raise SystemExit("--max-nodes 必须在 2~500 之间")
    if args.max_edges < 1 or args.max_edges > 3000:
        raise SystemExit("--max-edges 必须在 1~3000 之间")
    datasets = (
        ["facebook", "livejournal"]
        if args.dataset == "all"
        else [args.dataset]
    )
    for dataset in datasets:
        summary = build_dataset(
            dataset,
            args.output.resolve(),
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            seed=args.seed,
            iterations=args.iterations,
        )
        print(
            "已生成 %s：%s（%d 个视图）"
            % (dataset, summary["manifest"], len(summary["views"]))
        )


if __name__ == "__main__":
    main()
