# -*- coding: utf-8 -*-
"""Module 3: independent-cascade information propagation simulation.

The simulation is a synthetic Monte Carlo experiment.  It never represents
historical activity on Facebook or LiveJournal.

Graph semantics:
- facebook: undirected friendship graph; each undirected edge is available in
  both directions.
- livejournal / livejournal_e1: directed follow graph; activation can only
  travel from ``src`` to ``dst``.

Seed metrics:
- degree: undirected degree for Facebook, out-degree for directed LiveJournal;
- PageRank: loaded from the shared node-level asset;
- k-core: loaded from B's node-level core assignment asset (undirected core);
- cross-community: cross-community edge count from each node, using node-level
  community assignments (undirected incident edges for Facebook, outgoing edges
  for LiveJournal);
- random: one fresh K-node set per replicate, with at least three replicates.

All strategies in one replicate share the same pre-sampled edge thresholds.
This common-random-number design reduces variance when comparing strategies.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab.framework import (  # noqa: E402
    GRAPH_VIEW_DIRECTED,
    GRAPH_VIEW_UNDIRECTED_PROJECTION,
    GraphInput,
    ModuleScope,
    PARQUET_ROOT,
    RESULTS_ROOT,
    build_result_envelope,
    load_graph,
    resolve_parquet_root,
    results_dir,
    write_csv_file,
    write_module_summary,
)

STRATEGIES: tuple[str, ...] = (
    "degree",
    "pagerank",
    "kcore",
    "cross_community",
    "random",
)
STRATEGY_LABELS: dict[str, str] = {
    "degree": "度数最高",
    "pagerank": "PageRank 最高",
    "kcore": "k-core 最高",
    "cross_community": "跨社区连接最高",
    "random": "随机种子",
}
TARGET_COVERAGES: tuple[float, ...] = (0.10, 0.20, 0.30)
DEFAULT_PROBABILITY = 0.10
DEFAULT_SEED_COUNT = 20
DEFAULT_REPEATS = 30
DEFAULT_MAX_ROUNDS = 30
DEFAULT_BASE_SEED = 42
MINIMUM_REPEATS = 3


@dataclass(frozen=True)
class PreparedGraph:
    """Cleaned propagation graph plus CSR adjacency for fast simulation."""

    tag: str
    dataset: str
    directed: bool
    nodes: np.ndarray
    arc_src: np.ndarray
    arc_dst: np.ndarray
    indptr: np.ndarray
    adj_dst: np.ndarray
    adj_arc: np.ndarray
    projected_degree: np.ndarray
    in_degree: np.ndarray | None
    out_degree: np.ndarray | None
    input_info: dict


@dataclass(frozen=True)
class NodeMetrics:
    """Seed-ranking metrics aligned one-to-one with ``PreparedGraph.nodes``."""

    degree_metric: str
    degree_value: np.ndarray
    projected_degree: np.ndarray
    in_degree: np.ndarray | None
    out_degree: np.ndarray | None
    pagerank: np.ndarray
    core_number: np.ndarray
    community_id: np.ndarray
    cross_community_score: np.ndarray
    sources: dict


@dataclass(frozen=True)
class ExperimentOutput:
    strategies: pd.DataFrame
    curves: pd.DataFrame
    runs: pd.DataFrame
    run_curves: pd.DataFrame
    targets: pd.DataFrame
    overlap: pd.DataFrame
    wins: pd.DataFrame
    seeds: pd.DataFrame
    checks: dict


@dataclass(frozen=True)
class InteractivePropagationResult:
    """Ephemeral page rerun result; never written into official results."""

    summary: dict
    strategies: pd.DataFrame
    curves: pd.DataFrame
    runs: pd.DataFrame
    run_curves: pd.DataFrame
    targets: pd.DataFrame
    overlap: pd.DataFrame
    wins: pd.DataFrame
    seeds: pd.DataFrame


def _graph_view_for_tag(tag: str) -> str:
    dataset = str(tag).split("_", 1)[0]
    if dataset == "facebook":
        return GRAPH_VIEW_UNDIRECTED_PROJECTION
    if dataset == "livejournal":
        return GRAPH_VIEW_DIRECTED
    raise ValueError("仅支持已登记的 facebook / livejournal_e1 tag：%s" % tag)


def build_prepared_graph(graph_input: GraphInput) -> PreparedGraph:
    """Build propagation CSR adjacency from the public cleaned graph input."""
    if not isinstance(graph_input, GraphInput):
        raise TypeError("graph_input 必须是 framework.GraphInput")
    nodes = np.asarray(graph_input.nodes, dtype=np.int64)
    edge_frame = graph_input.edges
    if not isinstance(edge_frame, pd.DataFrame) or not {"src", "dst"}.issubset(edge_frame.columns):
        raise TypeError("GraphInput.edges 必须包含 src、dst 列")
    if graph_input.directed:
        src_ids = edge_frame["src"].to_numpy(dtype=np.int64)
        dst_ids = edge_frame["dst"].to_numpy(dtype=np.int64)
        src_idx = np.searchsorted(nodes, src_ids).astype(np.int64)
        dst_idx = np.searchsorted(nodes, dst_ids).astype(np.int64)
        if len(src_ids) and not (
            np.array_equal(nodes[src_idx], src_ids)
            and np.array_equal(nodes[dst_idx], dst_ids)
        ):
            raise ValueError("GraphInput 边表包含未声明节点")
        out_degree = np.bincount(src_idx, minlength=len(nodes)).astype(np.int64)
        in_degree = np.bincount(dst_idx, minlength=len(nodes)).astype(np.int64)
        if len(src_ids):
            unordered = np.sort(np.column_stack([src_ids, dst_ids]), axis=1)
            unordered_unique = np.unique(unordered, axis=0)
            u_idx = np.searchsorted(nodes, unordered_unique[:, 0]).astype(np.int64)
            v_idx = np.searchsorted(nodes, unordered_unique[:, 1]).astype(np.int64)
            projected_degree = (
                np.bincount(u_idx, minlength=len(nodes))
                + np.bincount(v_idx, minlength=len(nodes))
            ).astype(np.int64)
        else:
            projected_degree = np.zeros(len(nodes), dtype=np.int64)
        arc_src = src_idx
        arc_dst = dst_idx
    else:
        low_ids = edge_frame["src"].to_numpy(dtype=np.int64)
        high_ids = edge_frame["dst"].to_numpy(dtype=np.int64)
        low_idx = np.searchsorted(nodes, low_ids).astype(np.int64)
        high_idx = np.searchsorted(nodes, high_ids).astype(np.int64)
        if len(low_ids) and not (
            np.array_equal(nodes[low_idx], low_ids)
            and np.array_equal(nodes[high_idx], high_ids)
        ):
            raise ValueError("GraphInput 边表包含未声明节点")
        out_degree = None
        in_degree = None
        projected_degree = (
            np.bincount(low_idx, minlength=len(nodes))
            + np.bincount(high_idx, minlength=len(nodes))
        ).astype(np.int64)
        arc_src = np.concatenate([low_idx, high_idx])
        arc_dst = np.concatenate([high_idx, low_idx])

    arc_count = int(len(arc_src))
    if arc_count:
        order = np.lexsort((arc_dst, arc_src))
        adj_dst = arc_dst[order]
        adj_arc = order.astype(np.int64)
        counts = np.bincount(arc_src, minlength=len(nodes)).astype(np.int64)
    else:
        adj_dst = np.empty(0, dtype=np.int64)
        adj_arc = np.empty(0, dtype=np.int64)
        counts = np.zeros(len(nodes), dtype=np.int64)
    indptr = np.empty(len(nodes) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])

    input_info = dict(graph_input.input_info)
    input_info["simulation_arcs"] = arc_count
    return PreparedGraph(
        tag=graph_input.tag,
        dataset=graph_input.dataset,
        directed=bool(graph_input.directed),
        nodes=nodes,
        arc_src=arc_src,
        arc_dst=arc_dst,
        indptr=indptr,
        adj_dst=adj_dst,
        adj_arc=adj_arc,
        projected_degree=projected_degree,
        in_degree=in_degree,
        out_degree=out_degree,
        input_info=input_info,
    )


def load_prepared_graph(
    tag: str,
    *,
    parquet_root: str | Path = PARQUET_ROOT,
    view: str | None = None,
) -> PreparedGraph:
    """Load via the single public graph reader and build propagation CSR."""
    selected_view = view or _graph_view_for_tag(tag)
    graph_input = load_graph(tag, view=selected_view, parquet_root=parquet_root)
    return build_prepared_graph(graph_input)


def _asset_candidates(
    asset_root: Path,
    tag: str,
    relative: Path,
) -> list[tuple[Path, str]]:
    relative = Path(relative)
    return [
        (
            asset_root / "_derived" / tag / "ads" / relative,
            "data/parquet/_derived/%s/ads/%s" % (tag, relative.as_posix()),
        ),
        (
            asset_root / tag / "ads" / relative,
            "data/parquet/%s/ads/%s" % (tag, relative.as_posix()),
        ),
    ]


def _resolve_asset_dir(
    asset_root: Path,
    tag: str,
    relative: Path,
    *,
    hint: str = "",
) -> tuple[Path, str]:
    candidates = _asset_candidates(Path(asset_root), tag, relative)
    for directory, logical in candidates:
        if directory.is_dir() and any(directory.glob("*.parquet")):
            return directory, logical
    expected = "、".join(logical for _, logical in candidates)
    message = "缺少节点级分析资产：%s" % expected
    if hint:
        message += "；请先运行：" + hint
    raise FileNotFoundError(message)


def _read_aligned_columns(
    directory: Path,
    nodes: np.ndarray,
    columns: list[str],
) -> dict[str, np.ndarray]:
    table = pq.read_table(str(directory), columns=["node_id"] + columns)
    node_ids = np.asarray(
        table["node_id"].to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if len(node_ids) != len(nodes):
        raise ValueError(
            "节点指标行数 %d 与输入节点数 %d 不一致：%s"
            % (len(node_ids), len(nodes), directory)
        )
    order = np.argsort(node_ids, kind="stable")
    sorted_ids = node_ids[order]
    if not np.array_equal(sorted_ids, nodes):
        raise ValueError("节点指标未完整覆盖输入节点，或包含未声明节点：%s" % directory)
    return {
        column: np.asarray(table[column].to_numpy(zero_copy_only=False))[order]
        for column in columns
    }


def _validate_numeric_vector(values, name: str, *, allowed_negative: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("%s 包含 NaN/Infinity" % name)
    if not allowed_negative and np.any(array < 0):
        raise ValueError("%s 不能为负数" % name)
    return array


def _community_codes(community_id: np.ndarray) -> np.ndarray:
    codes, _ = pd.factorize(pd.Series(community_id), sort=False)
    codes = np.asarray(codes, dtype=np.int64)
    if np.any(codes < 0):
        raise ValueError("社区归属包含缺失值")
    return codes


def compute_cross_community_score(
    graph: PreparedGraph,
    community_id: np.ndarray,
) -> np.ndarray:
    """Count cross-community edges incident to each node.

    Facebook uses both arcs of each undirected cross-community edge.  Directed
    LiveJournal counts only outgoing arcs, matching the propagation direction.
    """
    community = np.asarray(community_id, dtype=object)
    if len(community) != len(graph.nodes):
        raise ValueError("社区归属长度与节点数不一致")
    if any(value is None or (isinstance(value, float) and math.isnan(value)) for value in community):
        raise ValueError("社区归属包含缺失值")
    codes = _community_codes(community)
    if len(graph.arc_src) == 0:
        return np.zeros(len(graph.nodes), dtype=np.int64)
    mask = codes[graph.arc_src] != codes[graph.arc_dst]
    if not np.any(mask):
        return np.zeros(len(graph.nodes), dtype=np.int64)
    return np.bincount(graph.arc_src[mask], minlength=len(graph.nodes)).astype(np.int64)


def load_node_metrics(
    graph: PreparedGraph,
    *,
    asset_root: Path = PARQUET_ROOT,
    community_algorithm: str | None = None,
) -> NodeMetrics:
    """Load shared PageRank/core/community assets without silent fallbacks."""
    asset_root = Path(asset_root)
    nodes = graph.nodes

    pagerank_dir, pagerank_logical = _resolve_asset_dir(
        asset_root,
        graph.tag,
        Path("pagerank_scores"),
        hint="src/08_pagerank_influence.py --dataset all",
    )
    pagerank = _validate_numeric_vector(
        _read_aligned_columns(pagerank_dir, nodes, ["score"])["score"],
        "PageRank",
    )

    core_dir, core_logical = _resolve_asset_dir(
        asset_root,
        graph.tag,
        Path("core_assignments"),
        hint="src/07_community_core_assets.py --part core",
    )
    core_raw = _validate_numeric_vector(
        _read_aligned_columns(core_dir, nodes, ["core_number"])["core_number"],
        "core_number",
    )
    core_number = np.rint(core_raw).astype(np.int64)

    algorithm = community_algorithm or ("louvain" if graph.dataset == "facebook" else "lpa")
    community_dir, community_logical = _resolve_asset_dir(
        asset_root,
        graph.tag,
        Path("community_assignments") / ("algorithm=%s" % algorithm),
        hint=(
            "src/07_community_core_assets.py --part facebook"
            if graph.dataset == "facebook"
            else "src/04_community.py --task lpa --dataset livejournal_e1"
        ),
    )
    community_raw = _read_aligned_columns(community_dir, nodes, ["group_id"])["group_id"]
    if pd.isna(pd.Series(community_raw)).any():
        raise ValueError("社区归属包含缺失值")
    community_id = pd.Series(community_raw).astype(str).to_numpy(dtype=object)
    if any(not value.strip() for value in community_id):
        raise ValueError("社区归属包含空值")

    if graph.directed:
        degree_metric = "out_degree"
        degree_value = graph.out_degree
    else:
        degree_metric = "projected_degree"
        degree_value = graph.projected_degree
    if degree_value is None:
        raise RuntimeError("seed degree metric unavailable")

    cross_score = compute_cross_community_score(graph, community_id)
    sources = {
        "degree": "computed_from_cleaned_%s"
        % ("directed_graph" if graph.directed else "undirected_graph"),
        "pagerank": pagerank_logical,
        "core_number": core_logical,
        "community_assignments": community_logical,
        "cross_community": (
            "computed_from_outgoing_cross_community_edges"
            if graph.directed
            else "computed_from_undirected_cross_community_edges"
        ),
    }
    return NodeMetrics(
        degree_metric=degree_metric,
        degree_value=np.asarray(degree_value, dtype=np.int64),
        projected_degree=graph.projected_degree,
        in_degree=graph.in_degree,
        out_degree=graph.out_degree,
        pagerank=pagerank,
        core_number=core_number,
        community_id=community_id,
        cross_community_score=cross_score,
        sources=sources,
    )


def select_fixed_seed_sets(
    graph: PreparedGraph,
    metrics: NodeMetrics,
    seed_count: int,
) -> dict[str, np.ndarray]:
    """Select deterministic K-node seed sets with node-id tie breaking."""
    n_nodes = len(graph.nodes)
    if seed_count < 1 or seed_count > n_nodes:
        raise ValueError("seed_count 必须在 1 到节点数 %d 之间" % n_nodes)

    def top_indices(score, name: str) -> np.ndarray:
        values = _validate_numeric_vector(score, name)
        if len(values) != n_nodes:
            raise ValueError("%s 长度与节点数不一致" % name)
        order = np.lexsort((graph.nodes, -values))
        return order[:seed_count].astype(np.int64)

    return {
        "degree": top_indices(metrics.degree_value, "degree_seed_score"),
        "pagerank": top_indices(metrics.pagerank, "pagerank"),
        "kcore": top_indices(metrics.core_number, "core_number"),
        "cross_community": top_indices(
            metrics.cross_community_score, "cross_community_score"
        ),
    }


def simulate_independent_cascade(
    graph: PreparedGraph,
    seed_indices,
    *,
    probability: float,
    max_rounds: int,
    edge_draws: np.ndarray,
) -> tuple[bytearray, list[dict], int, str]:
    """Run one synchronous independent-cascade simulation.

    A node attempts each outgoing arc exactly once, when the node first enters
    the frontier.  Nodes activated in one round only attempt propagation in the
    next round.  The same edge threshold array can be reused across strategies.
    """
    if not 0.0 <= float(probability) <= 1.0:
        raise ValueError("probability 必须在 [0, 1] 内")
    if int(max_rounds) < 1:
        raise ValueError("max_rounds 必须大于 0")
    n_nodes = len(graph.nodes)
    if len(edge_draws) != len(graph.arc_src):
        raise ValueError("edge_draws 长度与模拟弧数不一致")
    seeds = np.unique(np.asarray(list(seed_indices), dtype=np.int64))
    if len(seeds) == 0 or len(seeds) > n_nodes:
        raise ValueError("种子数量非法")
    if len(seeds) > 1:
        # Preserve the caller's K exactly; duplicate seeds would silently shrink K.
        raw = list(seed_indices)
        if len(raw) != len(seeds):
            raise ValueError("种子集合包含重复节点")

    active = bytearray(n_nodes)
    frontier: list[int] = []
    for node in seeds:
        idx = int(node)
        if idx < 0 or idx >= n_nodes:
            raise ValueError("种子节点索引越界：%d" % idx)
        active[idx] = 1
        frontier.append(idx)

    cumulative = len(frontier)
    curve = [
        {
            "round": 0,
            "cumulative_nodes": cumulative,
            "cumulative_coverage": cumulative / n_nodes,
            "new_nodes": cumulative,
        }
    ]
    if cumulative == n_nodes:
        return active, curve, 0, "all_nodes_reached"

    rounds_executed = 0
    stop_reason = "no_new_nodes"
    for round_number in range(1, int(max_rounds) + 1):
        new_nodes: list[int] = []
        for source in frontier:
            start = int(graph.indptr[source])
            end = int(graph.indptr[source + 1])
            for position in range(start, end):
                target = int(graph.adj_dst[position])
                if active[target]:
                    continue
                arc_id = int(graph.adj_arc[position])
                if edge_draws[arc_id] < probability:
                    active[target] = 1
                    new_nodes.append(target)
        if not new_nodes:
            stop_reason = "no_new_nodes"
            break
        frontier = new_nodes
        rounds_executed = round_number
        cumulative += len(new_nodes)
        curve.append(
            {
                "round": round_number,
                "cumulative_nodes": cumulative,
                "cumulative_coverage": cumulative / n_nodes,
                "new_nodes": len(new_nodes),
            }
        )
        if cumulative == n_nodes:
            stop_reason = "all_nodes_reached"
            break
    else:
        stop_reason = "max_rounds"
    return active, curve, rounds_executed, stop_reason


def _std(values) -> float:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return 0.0
    if len(array) == 1:
        return 0.0
    return float(np.std(array, ddof=1))


def _target_round(curve: list[dict], target: float) -> int | None:
    for point in curve:
        if float(point["cumulative_coverage"]) >= float(target):
            return int(point["round"])
    return None


def _seed_rows(
    graph: PreparedGraph,
    metrics: NodeMetrics,
    strategy: str,
    seed_indices: np.ndarray,
    seed_set: str,
) -> list[dict]:
    rows = []
    for rank, index in enumerate(seed_indices, 1):
        index = int(index)
        rows.append(
            {
                "dataset": graph.dataset,
                "tag": graph.tag,
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "seed_set": seed_set,
                "seed_rank": int(rank),
                "node_id": int(graph.nodes[index]),
                "degree_metric": metrics.degree_metric,
                "degree_value": int(metrics.degree_value[index]),
                "projected_degree": int(metrics.projected_degree[index]),
                "in_degree": (
                    None if metrics.in_degree is None else int(metrics.in_degree[index])
                ),
                "out_degree": (
                    None if metrics.out_degree is None else int(metrics.out_degree[index])
                ),
                "pagerank": float(metrics.pagerank[index]),
                "core_number": int(metrics.core_number[index]),
                "cross_community_score": int(metrics.cross_community_score[index]),
                "community_id": str(metrics.community_id[index]),
            }
        )
    return rows


def run_experiment(
    graph: PreparedGraph,
    metrics: NodeMetrics,
    *,
    probability: float,
    seed_count: int,
    repeats: int,
    max_rounds: int,
    base_seed: int,
    progress: Callable[[str], None] | None = None,
) -> ExperimentOutput:
    """Run the full five-strategy Monte Carlo experiment in memory."""
    if not 0.0 <= float(probability) <= 1.0:
        raise ValueError("probability 必须在 [0, 1] 内")
    if int(seed_count) < 1 or int(seed_count) > len(graph.nodes):
        raise ValueError("seed_count 必须在 1 到节点数 %d 之间" % len(graph.nodes))
    if int(repeats) < MINIMUM_REPEATS:
        raise ValueError(
            "repeats 至少为 %d，确保随机策略至少使用 %d 组种子集合"
            % (MINIMUM_REPEATS, MINIMUM_REPEATS)
        )
    if int(max_rounds) < 1:
        raise ValueError("max_rounds 必须大于 0")
    if int(base_seed) < 0:
        raise ValueError("base_seed 不能为负数")
    for name, score in (
        ("degree", metrics.degree_value),
        ("pagerank", metrics.pagerank),
        ("core_number", metrics.core_number),
        ("community_id", metrics.community_id),
        ("cross_community_score", metrics.cross_community_score),
    ):
        if len(score) != len(graph.nodes):
            raise ValueError("%s 长度与节点数不一致" % name)

    fixed_seeds = select_fixed_seed_sets(graph, metrics, int(seed_count))
    seed_rows: list[dict] = []
    for strategy in ("degree", "pagerank", "kcore", "cross_community"):
        seed_rows.extend(
            _seed_rows(graph, metrics, strategy, fixed_seeds[strategy], "fixed")
        )

    runs_rows: list[dict] = []
    run_curve_rows: list[dict] = []
    jaccard_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    cum_by_strategy: dict[str, list[np.ndarray]] = {s: [] for s in STRATEGIES}
    new_by_strategy: dict[str, list[np.ndarray]] = {s: [] for s in STRATEGIES}
    win_credits = {s: 0.0 for s in STRATEGIES}
    top_finishes = {s: 0 for s in STRATEGIES}
    monotonic_ok = True
    rng_name = "numpy.random.Generator(PCG64)"

    for replicate in range(1, int(repeats) + 1):
        replicate_seed = int(base_seed) + replicate - 1
        rng = np.random.Generator(np.random.PCG64(replicate_seed))
        edge_draws = rng.random(len(graph.arc_src), dtype=np.float64)
        random_seed_indices = np.sort(
            rng.choice(len(graph.nodes), size=int(seed_count), replace=False)
        ).astype(np.int64)
        seeds_for_rep = dict(fixed_seeds)
        seeds_for_rep["random"] = random_seed_indices
        seed_rows.extend(
            _seed_rows(
                graph,
                metrics,
                "random",
                random_seed_indices,
                "replicate_%d" % replicate,
            )
        )
        if progress is not None:
            progress(
                "%s：正在运行独立级联模拟 %d / %d"
                % (graph.tag, replicate, int(repeats))
            )

        replicate_runs: list[dict] = []
        final_active: dict[str, np.ndarray] = {}
        for strategy in STRATEGIES:
            active, curve, rounds_executed, stop_reason = simulate_independent_cascade(
                graph,
                seeds_for_rep[strategy],
                probability=float(probability),
                max_rounds=int(max_rounds),
                edge_draws=edge_draws,
            )
            if any(
                curve[index]["cumulative_nodes"] < curve[index - 1]["cumulative_nodes"]
                for index in range(1, len(curve))
            ):
                monotonic_ok = False
            final_covered = int(curve[-1]["cumulative_nodes"])
            final_coverage = float(final_covered / len(graph.nodes))
            new_covered = int(final_covered - int(seed_count))
            target_rounds = {
                int(round(target * 100)): _target_round(curve, target)
                for target in TARGET_COVERAGES
            }
            replicate_runs.append(
                {
                    "dataset": graph.dataset,
                    "tag": graph.tag,
                    "scope": "full" if graph.tag.split("_", 1)[0] == graph.tag else "sample",
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "replicate": int(replicate),
                    "replicate_seed": int(replicate_seed),
                    "seed_set": "fixed" if strategy != "random" else "replicate_%d" % replicate,
                    "seed_count": int(seed_count),
                    "probability": float(probability),
                    "max_rounds": int(max_rounds),
                    "final_covered": final_covered,
                    "final_coverage": final_coverage,
                    "new_covered": new_covered,
                    "unit_new_coverage": float(new_covered / int(seed_count)),
                    "rounds_executed": int(rounds_executed),
                    "stop_reason": stop_reason,
                    "target_10_round": target_rounds[10],
                    "target_20_round": target_rounds[20],
                    "target_30_round": target_rounds[30],
                }
            )
            for point in curve:
                run_curve_rows.append(
                    {
                        "dataset": graph.dataset,
                        "tag": graph.tag,
                        "strategy": strategy,
                        "strategy_label": STRATEGY_LABELS[strategy],
                        "replicate": int(replicate),
                        "round": int(point["round"]),
                        "cumulative_nodes": int(point["cumulative_nodes"]),
                        "cumulative_coverage": float(point["cumulative_coverage"]),
                        "new_nodes": int(point["new_nodes"]),
                        "stopped": bool(point["round"] == curve[-1]["round"]),
                    }
                )
            padded_cumulative = np.full(
                int(max_rounds) + 1, final_covered, dtype=np.float64
            )
            padded_new = np.zeros(int(max_rounds) + 1, dtype=np.float64)
            for point in curve:
                padded_cumulative[int(point["round"])] = int(point["cumulative_nodes"])
                padded_new[int(point["round"])] = int(point["new_nodes"])
            cum_by_strategy[strategy].append(padded_cumulative)
            new_by_strategy[strategy].append(padded_new)
            final_active[strategy] = np.frombuffer(active, dtype=np.uint8)

        max_final = max(row["final_covered"] for row in replicate_runs)
        winners = [
            row["strategy"] for row in replicate_runs if row["final_covered"] == max_final
        ]
        win_share = 1.0 / len(winners)
        for row in replicate_runs:
            row["is_top"] = row["strategy"] in winners
            row["win_credit"] = win_share if row["is_top"] else 0.0
            if row["is_top"]:
                win_credits[row["strategy"]] += win_share
                top_finishes[row["strategy"]] += 1
            runs_rows.append(row)

        for i, strategy_a in enumerate(STRATEGIES):
            for j in range(i, len(STRATEGIES)):
                strategy_b = STRATEGIES[j]
                if i == j:
                    similarity = 1.0
                else:
                    union = np.count_nonzero(
                        final_active[strategy_a] | final_active[strategy_b]
                    )
                    intersection = np.count_nonzero(
                        final_active[strategy_a] & final_active[strategy_b]
                    )
                    similarity = float(intersection / union) if union else 1.0
                jaccard_samples[(strategy_a, strategy_b)].append(similarity)
                if i != j:
                    jaccard_samples[(strategy_b, strategy_a)].append(similarity)

    runs_df = pd.DataFrame(runs_rows)
    run_curves_df = pd.DataFrame(run_curve_rows)
    seeds_df = pd.DataFrame(seed_rows)
    for column in ("target_10_round", "target_20_round", "target_30_round"):
        runs_df[column] = pd.array(runs_df[column].tolist(), dtype="Int64")

    curve_rows: list[dict] = []
    for strategy in STRATEGIES:
        cumulative_matrix = np.stack(cum_by_strategy[strategy], axis=0)
        new_matrix = np.stack(new_by_strategy[strategy], axis=0)
        coverage_matrix = cumulative_matrix / float(len(graph.nodes))
        for round_number in range(int(max_rounds) + 1):
            cumulative_values = cumulative_matrix[:, round_number]
            coverage_values = coverage_matrix[:, round_number]
            new_values = new_matrix[:, round_number]
            curve_rows.append(
                {
                    "dataset": graph.dataset,
                    "tag": graph.tag,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "round": int(round_number),
                    "runs": int(len(cumulative_values)),
                    "mean_cumulative_nodes": float(np.mean(cumulative_values)),
                    "std_cumulative_nodes": _std(cumulative_values),
                    "mean_coverage": float(np.mean(coverage_values)),
                    "std_coverage": _std(coverage_values),
                    "min_coverage": float(np.min(coverage_values)),
                    "max_coverage": float(np.max(coverage_values)),
                    "mean_new_nodes": float(np.mean(new_values)),
                    "std_new_nodes": _std(new_values),
                }
            )
    curves_df = pd.DataFrame(curve_rows)

    strategy_rows: list[dict] = []
    for strategy in STRATEGIES:
        subset = runs_df[runs_df["strategy"] == strategy]
        final_cov = subset["final_coverage"].to_numpy(dtype=np.float64)
        final_nodes = subset["final_covered"].to_numpy(dtype=np.float64)
        unit_cov = subset["unit_new_coverage"].to_numpy(dtype=np.float64)
        executed = subset["rounds_executed"].to_numpy(dtype=np.float64)
        strategy_rows.append(
            {
                "dataset": graph.dataset,
                "tag": graph.tag,
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "repeats": int(len(subset)),
                "seed_count": int(seed_count),
                "final_coverage_mean": float(np.mean(final_cov)),
                "final_coverage_std": _std(final_cov),
                "final_coverage_min": float(np.min(final_cov)),
                "final_coverage_max": float(np.max(final_cov)),
                "final_covered_mean": float(np.mean(final_nodes)),
                "final_covered_std": _std(final_nodes),
                "new_covered_mean": float(np.mean(final_nodes - int(seed_count))),
                "unit_new_coverage_mean": float(np.mean(unit_cov)),
                "unit_new_coverage_std": _std(unit_cov),
                "mean_rounds_executed": float(np.mean(executed)),
                "wins": float(win_credits[strategy]),
                "win_rate": float(win_credits[strategy] / int(repeats)),
                "top_finishes": int(top_finishes[strategy]),
            }
        )
    strategies_df = pd.DataFrame(strategy_rows)

    wins_rows: list[dict] = []
    for strategy in STRATEGIES:
        wins_rows.append(
            {
                "dataset": graph.dataset,
                "tag": graph.tag,
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "wins": float(win_credits[strategy]),
                "win_rate": float(win_credits[strategy] / int(repeats)),
                "top_finishes": int(top_finishes[strategy]),
                "repeats": int(repeats),
            }
        )
    wins_df = pd.DataFrame(wins_rows)

    target_rows: list[dict] = []
    for strategy in STRATEGIES:
        subset = runs_df[runs_df["strategy"] == strategy]
        for target in TARGET_COVERAGES:
            percent = int(round(target * 100))
            column = "target_%d_round" % percent
            rounds = [int(value) for value in subset[column].dropna().tolist()]
            reached = len(rounds)
            target_rows.append(
                {
                    "dataset": graph.dataset,
                    "tag": graph.tag,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "target_percent": percent,
                    "target_coverage": float(target),
                    "repeats": int(repeats),
                    "reached_runs": int(reached),
                    "reached_rate": float(reached / int(repeats)),
                    "mean_rounds": float(np.mean(rounds)) if rounds else None,
                    "median_rounds": float(np.median(rounds)) if rounds else None,
                    "min_round": int(min(rounds)) if rounds else None,
                    "max_round": int(max(rounds)) if rounds else None,
                    "status": "reached" if rounds else "not_reached",
                }
            )
    targets_df = pd.DataFrame(target_rows)

    overlap_rows: list[dict] = []
    for strategy_a in STRATEGIES:
        for strategy_b in STRATEGIES:
            values = jaccard_samples[(strategy_a, strategy_b)]
            overlap_rows.append(
                {
                    "dataset": graph.dataset,
                    "tag": graph.tag,
                    "strategy_a": strategy_a,
                    "strategy_a_label": STRATEGY_LABELS[strategy_a],
                    "strategy_b": strategy_b,
                    "strategy_b_label": STRATEGY_LABELS[strategy_b],
                    "mean_jaccard": float(np.mean(values)),
                    "std_jaccard": _std(values),
                    "min_jaccard": float(np.min(values)),
                    "max_jaccard": float(np.max(values)),
                    "replicates": int(len(values)),
                }
            )
    overlap_df = pd.DataFrame(overlap_rows)

    diagonal = [
        float(row.mean_jaccard)
        for row in overlap_df[overlap_df["strategy_a"] == overlap_df["strategy_b"]].itertuples()
    ]
    random_seed_sets = (
        seeds_df[seeds_df["strategy"] == "random"]["seed_set"].nunique()
        if len(seeds_df)
        else 0
    )
    checks = {
        "five_strategies_present": set(runs_df["strategy"]) == set(STRATEGIES),
        "seed_count_equal_across_strategies": bool(
            (runs_df["seed_count"] == int(seed_count)).all()
        ),
        "repeats_match_for_all_strategies": bool(
            all(
                len(runs_df[runs_df["strategy"] == strategy]) == int(repeats)
                for strategy in STRATEGIES
            )
        ),
        "all_runs_saved": bool(len(runs_df) == len(STRATEGIES) * int(repeats)),
        "random_seed_sets_at_least_three": bool(
            int(repeats) >= MINIMUM_REPEATS
            and int(random_seed_sets) == int(repeats)
        ),
        "curves_monotonic": bool(monotonic_ok),
        "coverage_in_range": bool(
            runs_df["final_coverage"].between(0.0, 1.0).all()
            and curves_df["mean_coverage"].between(0.0, 1.0).all()
        ),
        "overlap_diagonal_one": bool(
            len(diagonal) == len(STRATEGIES)
            and all(abs(value - 1.0) < 1e-12 for value in diagonal)
        ),
        "overlap_in_range": bool(
            overlap_df["mean_jaccard"].between(0.0, 1.0).all()
        ),
        "wins_sum_to_repeats": bool(
            abs(sum(win_credits.values()) - int(repeats)) < 1e-9
        ),
        "direction_matches_dataset": bool(
            graph.directed == (graph.dataset == "livejournal")
        ),
        "node_metrics_aligned": bool(
            all(len(values) == len(graph.nodes) for values in (
                metrics.degree_value,
                metrics.pagerank,
                metrics.core_number,
                metrics.community_id,
                metrics.cross_community_score,
            ))
        ),
    }
    return ExperimentOutput(
        strategies=strategies_df,
        curves=curves_df,
        runs=runs_df,
        run_curves=run_curves_df,
        targets=targets_df,
        overlap=overlap_df,
        wins=wins_df,
        seeds=seeds_df,
        checks=checks,
    )


def _rounded(value, digits: int = 6):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _build_result_payload(
    output: ExperimentOutput,
    *,
    files: Mapping[str, str],
    probability: float,
    seed_count: int,
    repeats: int,
    max_rounds: int,
    base_seed: int,
    community_algorithm: str,
    run_kind: str,
) -> dict:
    target_lookup: dict[tuple[str, int], dict] = {
        (row.strategy, int(row.target_percent)): row
        for row in output.targets.itertuples(index=False)
    }
    strategy_records = []
    for row in output.strategies.itertuples(index=False):
        targets = {}
        for target in TARGET_COVERAGES:
            percent = int(round(target * 100))
            target_row = target_lookup.get((row.strategy, percent))
            targets[str(percent)] = {
                "reached_runs": int(target_row.reached_runs) if target_row else 0,
                "reached_rate": _rounded(target_row.reached_rate if target_row else 0.0),
                "mean_rounds": _rounded(target_row.mean_rounds if target_row else None, 4),
            }
        strategy_records.append(
            {
                "strategy": row.strategy,
                "label": row.strategy_label,
                "final_coverage_mean": _rounded(row.final_coverage_mean),
                "final_coverage_std": _rounded(row.final_coverage_std),
                "final_coverage_min": _rounded(row.final_coverage_min),
                "final_coverage_max": _rounded(row.final_coverage_max),
                "final_covered_mean": _rounded(row.final_covered_mean, 3),
                "unit_new_coverage_mean": _rounded(row.unit_new_coverage_mean, 4),
                "wins": _rounded(row.wins, 4),
                "win_rate": _rounded(row.win_rate),
                "top_finishes": int(row.top_finishes),
                "target_rounds": targets,
            }
        )
    overlap_records = [
        {
            "strategy_a": row.strategy_a,
            "strategy_b": row.strategy_b,
            "mean_jaccard": _rounded(row.mean_jaccard),
            "std_jaccard": _rounded(row.std_jaccard),
            "replicates": int(row.replicates),
        }
        for row in output.overlap.itertuples(index=False)
    ]
    win_records = [
        {
            "strategy": row.strategy,
            "wins": _rounded(row.wins, 4),
            "win_rate": _rounded(row.win_rate),
            "top_finishes": int(row.top_finishes),
        }
        for row in output.wins.itertuples(index=False)
    ]
    return {
        "label": "独立级联传播模拟",
        "not_real_history": True,
        "model": "independent_cascade",
        "run_kind": run_kind,
        "official_result": run_kind == "official",
        "round_axis": list(range(int(max_rounds) + 1)),
        "target_coverages": list(TARGET_COVERAGES),
        "strategies": strategy_records,
        "overlap_jaccard": overlap_records,
        "wins": win_records,
        "checks": {key: bool(value) for key, value in output.checks.items()},
        "files": dict(files),
        "parameters": {
            "probability": float(probability),
            "seed_count": int(seed_count),
            "repeats": int(repeats),
            "max_rounds": int(max_rounds),
            "base_seed": int(base_seed),
            "community_algorithm": str(community_algorithm),
            "run_kind": run_kind,
            "official_result": run_kind == "official",
        },
    }


def _prepare_propagation_run(
    tag: str,
    *,
    probability: float,
    seed_count: int,
    repeats: int,
    max_rounds: int,
    base_seed: int,
    data_root: str | Path,
    assets_root: str | Path | None,
    results_root: str | Path,
    community_algorithm: str | None,
    run_kind: str,
    progress: Callable[[str], None] | None,
) -> dict:
    if run_kind not in ("official", "interactive"):
        raise ValueError("run_kind 必须是 official 或 interactive")
    started = time.perf_counter()
    parquet_root = resolve_parquet_root(data_root)
    asset_root = (
        parquet_root if assets_root is None else resolve_parquet_root(assets_root)
    )
    results_root = Path(results_root)
    scope = ModuleScope.from_tag(tag, results_root=results_root)
    graph = load_prepared_graph(tag, parquet_root=parquet_root)
    metrics = load_node_metrics(
        graph,
        asset_root=asset_root,
        community_algorithm=community_algorithm,
    )
    algorithm = community_algorithm or (
        "louvain" if graph.dataset == "facebook" else "lpa"
    )
    output = run_experiment(
        graph,
        metrics,
        probability=probability,
        seed_count=seed_count,
        repeats=repeats,
        max_rounds=max_rounds,
        base_seed=base_seed,
        progress=progress,
    )
    parameters = {
        "model": "independent_cascade",
        "probability": float(probability),
        "seed_count": int(seed_count),
        "repeats": int(repeats),
        "max_rounds": int(max_rounds),
        "base_seed": int(base_seed),
        "replicate_seed_rule": "base_seed + replicate - 1",
        "target_coverages": list(TARGET_COVERAGES),
        "degree_seed_metric": metrics.degree_metric,
        "tie_break": "node_id ascending",
        "random_seed_sets": int(repeats),
        "common_random_numbers": "同一 replicate 内五种策略共享同一组预先抽取的边阈值",
        "edge_attempt_rule": (
            "已激活节点首次进入前沿时对每条出边尝试一次；同轮新增节点下一轮才继续传播"
        ),
        "stop_rule": "无新增节点、覆盖全图或达到 max_rounds 时停止",
        "graph_view": graph.input_info.get("view"),
        "community_algorithm": algorithm,
        "cross_community_rule": (
            "有向图中指向不同社区邻居的出边数"
            if graph.directed
            else "无向图中跨社区邻居边数"
        ),
        "rng": "numpy.random.Generator(PCG64)",
        "std_ddof": 1,
        "run_kind": run_kind,
        "official_result": run_kind == "official",
        "persistence": (
            "results/propagation/" if run_kind == "official" else "session_memory_only"
        ),
    }
    input_payload = {
        "vertices": int(graph.input_info["vertices"]),
        "input_edge_rows": int(graph.input_info["input_edge_rows"]),
        "edges": int(graph.input_info["edges"]),
        "simulation_arcs": int(graph.input_info["simulation_arcs"]),
        "self_loops_removed": int(graph.input_info["self_loops_removed"]),
        "duplicate_edges_removed": int(graph.input_info["duplicate_edges_removed"]),
        "directed": bool(graph.directed),
        "graph_type": graph.input_info["graph_type"],
        "graph_view": graph.input_info.get("view"),
        "missing_endpoint_nodes_added": int(
            graph.input_info.get("missing_endpoint_nodes_added", 0)
        ),
        "input_paths": list(graph.input_info["input_paths"]),
        "node_metric_sources": dict(metrics.sources),
    }
    limitations = [
        "本结果是独立级联传播模拟，基于统一传播概率的合成随机实验，不是平台真实历史转发。",
        "所有策略共用同一传播概率和同一重复编号下的边阈值；随机策略每个重复选取一组新的 K 个种子。",
        "PageRank、k-core 与社区归属均来自当前分析层输入；跨社区策略依赖所选社区划分。",
    ]
    if graph.dataset == "facebook":
        limitations.insert(
            1,
            "Facebook 按全量无向好友关系双向传播；当前口径不外推到其他图。",
        )
    else:
        limitations.insert(
            1,
            "LiveJournal 按有向关注边 source→target 传播；正式结果是 1% 边抽样，不得外推为 LiveJournal 全图。",
        )
    if run_kind == "official":
        limitations.append(
            "正式结果写入 results/propagation/；页面交互重跑只保存在当前会话，不覆盖正式结果。"
        )
    else:
        limitations.append(
            "本次为页面交互重跑的临时结果，只保存在当前会话，不写入或覆盖 results/propagation/ 正式结果。"
        )
    return {
        "tag": tag,
        "scope": scope,
        "graph": graph,
        "metrics": metrics,
        "output": output,
        "algorithm": algorithm,
        "parameters": parameters,
        "input_payload": input_payload,
        "limitations": limitations,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }


def run_propagation(
    tag: str,
    *,
    probability: float = DEFAULT_PROBABILITY,
    seed_count: int = DEFAULT_SEED_COUNT,
    repeats: int = DEFAULT_REPEATS,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    base_seed: int = DEFAULT_BASE_SEED,
    data_root: str | Path = PARQUET_ROOT,
    assets_root: str | Path | None = None,
    results_root: str | Path = RESULTS_ROOT,
    community_algorithm: str | None = None,
    generated_at_utc: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, dict]:
    """Run and persist the official propagation result files for ``tag``."""
    run = _prepare_propagation_run(
        tag,
        probability=probability,
        seed_count=seed_count,
        repeats=repeats,
        max_rounds=max_rounds,
        base_seed=base_seed,
        data_root=data_root,
        assets_root=assets_root,
        results_root=results_root,
        community_algorithm=community_algorithm,
        run_kind="official",
        progress=progress,
    )
    output = run["output"]
    output_dir = results_dir("propagation", Path(results_root))
    filenames = {
        "strategies": "%s_strategies.csv" % tag,
        "curves": "%s_curves.csv" % tag,
        "runs": "%s_runs.csv" % tag,
        "run_curves": "%s_run_curves.csv" % tag,
        "targets": "%s_targets.csv" % tag,
        "overlap": "%s_overlap.csv" % tag,
        "wins": "%s_wins.csv" % tag,
        "seeds": "%s_seeds.csv" % tag,
    }
    write_csv_file(output_dir / filenames["strategies"], output.strategies)
    write_csv_file(output_dir / filenames["curves"], output.curves)
    write_csv_file(output_dir / filenames["runs"], output.runs)
    write_csv_file(output_dir / filenames["run_curves"], output.run_curves)
    write_csv_file(output_dir / filenames["targets"], output.targets)
    write_csv_file(output_dir / filenames["overlap"], output.overlap)
    write_csv_file(output_dir / filenames["wins"], output.wins)
    write_csv_file(output_dir / filenames["seeds"], output.seeds)

    logical_files = {
        key: "results/propagation/%s" % filename for key, filename in filenames.items()
    }
    logical_files["summary"] = "results/propagation/%s_summary.json" % tag
    result_payload = _build_result_payload(
        output,
        files=logical_files,
        probability=probability,
        seed_count=seed_count,
        repeats=repeats,
        max_rounds=max_rounds,
        base_seed=base_seed,
        community_algorithm=run["algorithm"],
        run_kind="official",
    )
    result_payload["runtime_seconds"] = run["runtime_seconds"]
    summary_path, payload = write_module_summary(
        module="propagation",
        tag=tag,
        scope=run["scope"],
        parameters=run["parameters"],
        input_info=run["input_payload"],
        result=result_payload,
        limitations=run["limitations"],
        script="src/network_lab/propagation.py",
        root=Path(results_root),
        generated_at_utc=generated_at_utc,
    )
    return summary_path, payload


def run_interactive_propagation(
    tag: str,
    *,
    probability: float = DEFAULT_PROBABILITY,
    seed_count: int = DEFAULT_SEED_COUNT,
    repeats: int = DEFAULT_REPEATS,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    base_seed: int = DEFAULT_BASE_SEED,
    data_root: str | Path = PARQUET_ROOT,
    assets_root: str | Path | None = None,
    results_root: str | Path = RESULTS_ROOT,
    community_algorithm: str | None = None,
    generated_at_utc: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> InteractivePropagationResult:
    """Compute a page rerun in memory without touching official result files."""
    run = _prepare_propagation_run(
        tag,
        probability=probability,
        seed_count=seed_count,
        repeats=repeats,
        max_rounds=max_rounds,
        base_seed=base_seed,
        data_root=data_root,
        assets_root=assets_root,
        results_root=results_root,
        community_algorithm=community_algorithm,
        run_kind="interactive",
        progress=progress,
    )
    output = run["output"]
    result_payload = _build_result_payload(
        output,
        files={},
        probability=probability,
        seed_count=seed_count,
        repeats=repeats,
        max_rounds=max_rounds,
        base_seed=base_seed,
        community_algorithm=run["algorithm"],
        run_kind="interactive",
    )
    result_payload["runtime_seconds"] = run["runtime_seconds"]
    envelope = build_result_envelope(
        module="propagation",
        scope=run["scope"],
        parameters=run["parameters"],
        input_info=run["input_payload"],
        result=result_payload,
        limitations=run["limitations"],
        script="src/network_lab/propagation.py",
        status="success",
        generated_at_utc=generated_at_utc,
    )
    return InteractivePropagationResult(
        summary=envelope,
        strategies=output.strategies,
        curves=output.curves,
        runs=output.runs,
        run_curves=output.run_curves,
        targets=output.targets,
        overlap=output.overlap,
        wins=output.wins,
        seeds=output.seeds,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="模块 3：独立级联信息传播模拟（不是真实历史转发）"
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "facebook", "livejournal_e1"],
        default="all",
    )
    parser.add_argument("--probability", type=float, default=DEFAULT_PROBABILITY)
    parser.add_argument("--seed-count", type=int, default=DEFAULT_SEED_COUNT)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--data-root", type=Path, default=PARQUET_ROOT)
    parser.add_argument("--assets-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--community-algorithm", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tags = (
        ["facebook", "livejournal_e1"]
        if args.dataset == "all"
        else [args.dataset]
    )
    for tag in tags:
        path, payload = run_propagation(
            tag,
            probability=args.probability,
            seed_count=args.seed_count,
            repeats=args.repeats,
            max_rounds=args.max_rounds,
            base_seed=args.seed,
            data_root=args.data_root,
            assets_root=args.assets_root,
            results_root=args.results_root,
            community_algorithm=args.community_algorithm,
            progress=lambda message: print(message, flush=True),
        )
        strategy_rows = payload["result"]["strategies"]
        best = max(strategy_rows, key=lambda item: item["final_coverage_mean"] or 0.0)
        print(
            "%s: %d 次重复 × %d 策略；覆盖最高策略 %s（%.2f%%）"
            % (
                tag,
                payload["parameters"]["repeats"],
                len(strategy_rows),
                best["label"],
                (best["final_coverage_mean"] or 0.0) * 100,
            )
        )
        print("已写出：%s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
