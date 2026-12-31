# -*- coding: utf-8 -*-
"""
08_pagerank_influence.py —— C 任务：节点级 PageRank 与影响力资产。

职责：
    1. 在明确的图范围与方向口径下计算确定性 PageRank；
    2. 按公共契约写出节点级 Parquet：
       data/parquet/<tag>/ads/pagerank_scores/part-00000.parquet
    3. 写出可审计的汇总 JSON 与 Top20 CSV。

本脚本不写 results/graph_views/。A 的 build_graph_views.py 读取本脚本写出的
Parquet，把得分并入网络视图；页面只读取正式汇总与 A 的图视图。

数据范围：
    - facebook：facebook 全量无向好友图（对称转移）；
    - livejournal_e1：默认且正式口径为 1% 边抽样 DWD 有向图；
      只有显式指定 --livejournal-source auto/view 时才允许回退到 A 的
      公开局部展示视图，并明确标记为非正式展示视图范围。

用法：
    .venv\\Scripts\\python.exe src\\08_pagerank_influence.py --dataset all
    .venv\\Scripts\\python.exe src\\08_pagerank_influence.py --dataset facebook
    .venv\\Scripts\\python.exe src\\08_pagerank_influence.py --dataset livejournal --livejournal-source parquet
    .venv\\Scripts\\python.exe src\\08_pagerank_influence.py --dataset livejournal --data-root C:\\Bigdata\\data\\parquet
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import dashboard_graph as graph  # noqa: E402


PARQUET_ROOT = PROJECT_ROOT / "data" / "parquet"
RESULTS_ROOT = PROJECT_ROOT / "results"
GRAPH_VIEWS_ROOT = RESULTS_ROOT / "graph_views"

DEFAULT_DAMPING = 0.85
DEFAULT_MAX_ITER = 200
DEFAULT_TOL = 1e-10
DEFAULT_TOPK = 20


@dataclass(frozen=True)
class GraphInput:
    dataset: str
    tag: str
    graph_type: str
    scope: str
    sample_frac: float | None
    sample_mode: str | None
    nodes: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    directed: bool
    input_kind: str
    scope_label: str
    input_paths: tuple[str, ...]
    visual_sample: bool = False
    input_view_id: str | None = None


def _logical_path(path: Path) -> str:
    """返回机器无关的项目或 Parquet 逻辑路径，支持外部 --data-root。"""
    resolved = Path(path).resolve()
    for base, prefix in (
        (PROJECT_ROOT.resolve(), Path()),
        (PARQUET_ROOT.resolve(), Path("data") / "parquet"),
    ):
        try:
            relative = resolved.relative_to(base)
        except ValueError:
            continue
        return (prefix / relative).as_posix()
    raise ValueError("路径不在项目或 Parquet 根目录内：%s" % path)


def configure_data_root(raw_path: str | Path) -> Path:
    """配置 Parquet 数据根目录，允许指向 data/parquet 或其仓库根目录。"""
    global PARQUET_ROOT
    candidate = Path(raw_path).expanduser().resolve()
    if (candidate / "data" / "parquet").is_dir():
        candidate = candidate / "data" / "parquet"
    if not candidate.is_dir():
        raise FileNotFoundError("找不到 Parquet 数据根目录：%s" % candidate)
    PARQUET_ROOT = candidate
    return candidate


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_table(directory: Path, columns: list[str]) -> pa.Table:
    if not directory.is_dir():
        raise FileNotFoundError("找不到分析输入目录：%s" % directory)
    try:
        return pq.read_table(str(directory), columns=columns)
    except Exception as exc:
        raise RuntimeError("读取 Parquet 失败：%s（%s）" % (directory, exc)) from exc


def _load_dwd_graph(tag: str, *, directed: bool, tag_for_scope: str | None = None) -> GraphInput:
    edges_dir = PARQUET_ROOT / tag / "edges"
    vertices_dir = PARQUET_ROOT / tag / "vertices"
    edge_table = _read_table(edges_dir, ["src", "dst"])
    src_values = [int(value) for value in edge_table["src"].to_pylist()]
    dst_values = [int(value) for value in edge_table["dst"].to_pylist()]
    edges = tuple(zip(src_values, dst_values))
    if vertices_dir.is_dir():
        vertex_table = _read_table(vertices_dir, ["id"])
        nodes = tuple(sorted({int(value) for value in vertex_table["id"].to_pylist()}))
    else:
        nodes = tuple(sorted({value for edge in edges for value in edge}))

    if tag == "facebook":
        return GraphInput(
            dataset="facebook",
            tag=tag,
            graph_type="undirected",
            scope="full",
            sample_frac=1.0,
            sample_mode=None,
            nodes=nodes,
            edges=edges,
            directed=False,
            input_kind="dwd_parquet",
            scope_label="全量无向 Facebook 好友图（facebook_combined；每条无向边作为双向转移）",
            input_paths=(
                (_logical_path(edges_dir), _logical_path(vertices_dir))
                if vertices_dir.is_dir()
                else (_logical_path(edges_dir),)
            ),
        )

    return GraphInput(
        dataset="livejournal",
        tag=tag,
        graph_type="directed",
        scope="sample",
        sample_frac=0.01,
        sample_mode="edge",
        nodes=nodes,
        edges=edges,
        directed=True,
        input_kind="dwd_parquet",
        scope_label=tag_for_scope or "livejournal_e1 的 1% 边抽样有向图",
        input_paths=(
            (_logical_path(edges_dir), _logical_path(vertices_dir))
            if vertices_dir.is_dir()
            else (_logical_path(edges_dir),)
        ),
    )


def load_facebook_input() -> GraphInput:
    return _load_dwd_graph("facebook", directed=False)


def _view_is_plain_person_graph(view: dict) -> bool:
    nodes = view.get("nodes") or []
    return (
        view.get("view_kind") == "node_network"
        and bool(nodes)
        and all(
            node.get("kind") == "person"
            and str(node.get("source_id", "")).lstrip("-").isdigit()
            for node in nodes
        )
    )


def _load_public_livejournal_view() -> GraphInput:
    manifest = graph.load_manifest(GRAPH_VIEWS_ROOT, "livejournal")
    if manifest is None:
        raise FileNotFoundError("找不到 A 的 LiveJournal 图视图 manifest")
    ordered_entries = []
    default_entry = graph.choose_default(manifest)
    if default_entry is not None:
        ordered_entries.append(default_entry)
    ordered_entries.extend(
        entry for entry in manifest.get("views") or [] if entry is not default_entry
    )
    for entry in ordered_entries:
        view = graph.load_view(GRAPH_VIEWS_ROOT, "livejournal", entry)
        if view is None or not _view_is_plain_person_graph(view):
            continue
        raw_by_view_id = {
            str(node["id"]): int(node["source_id"])
            for node in view["nodes"]
        }
        nodes = tuple(sorted(set(raw_by_view_id.values())))
        edges = tuple(
            (raw_by_view_id[str(edge["source"])], raw_by_view_id[str(edge["target"])])
            for edge in view.get("edges") or []
            if str(edge.get("source")) in raw_by_view_id
            and str(edge.get("target")) in raw_by_view_id
        )
        scope = view.get("scope") or {}
        view_path = RESULTS_ROOT / "graph_views" / "livejournal" / entry["path"]
        return GraphInput(
            dataset="livejournal",
            tag="livejournal_e1",
            graph_type="directed" if view.get("directed") else "undirected",
            scope="sample",
            sample_frac=float(scope.get("sample_frac", 0.01)),
            sample_mode=scope.get("sample_mode", "edge"),
            nodes=nodes,
            edges=edges,
            directed=bool(view.get("directed")),
            input_kind="a_public_local_view",
            scope_label=(
                "livejournal_e1 的 1%% 边抽样之上的公开局部展示视图"
                "（%s 节点 / %s 边，经视觉裁剪）；仅代表当前视图内排序，"
                "不代表 1%% 全样本或全图" % (len(nodes), len(view.get("edges") or []))
            ),
            input_paths=(_logical_path(view_path),),
            visual_sample=bool(scope.get("visual_sample", True)),
            input_view_id=str(entry.get("id") or view.get("view_id") or ""),
        )
    raise FileNotFoundError("A 的 LiveJournal 图视图中没有可用的节点网络")


def load_livejournal_input(source: str = "parquet") -> GraphInput:
    edges_dir = PARQUET_ROOT / "livejournal_e1" / "edges"
    if source == "parquet" or (source == "auto" and edges_dir.is_dir()):
        return _load_dwd_graph("livejournal_e1", directed=True)
    if source in ("auto", "view"):
        return _load_public_livejournal_view()
    raise ValueError("不支持的 livejournal source：%s" % source)


def build_adjacency(
    nodes: tuple[int, ...],
    edges: tuple[tuple[int, int], ...],
    *,
    directed: bool,
) -> tuple[list[int], list[list[int]], dict]:
    """生成去重、去自环的邻接表；无向边显式加入两个方向。"""
    raw_nodes = set(int(node) for node in nodes)
    for src, dst in edges:
        raw_nodes.add(int(src))
        raw_nodes.add(int(dst))
    ordered_nodes = sorted(raw_nodes)
    index = {node: pos for pos, node in enumerate(ordered_nodes)}
    outgoing_sets = [set() for _ in ordered_nodes]
    self_loops_removed = 0
    for raw_src, raw_dst in edges:
        src, dst = int(raw_src), int(raw_dst)
        if src == dst:
            self_loops_removed += 1
            continue
        if directed:
            outgoing_sets[index[src]].add(index[dst])
        else:
            outgoing_sets[index[src]].add(index[dst])
            outgoing_sets[index[dst]].add(index[src])
    outgoing = [tuple(sorted(neighbors)) for neighbors in outgoing_sets]
    if directed:
        unique_edges = sum(len(neighbors) for neighbors in outgoing)
    else:
        unique_edges = sum(len(neighbors) for neighbors in outgoing) // 2
    stats = {
        "input_edge_rows": len(edges),
        "graph_edges": int(unique_edges),
        "self_loops_removed": int(self_loops_removed),
        "duplicate_or_reverse_edges_removed": int(
            max(0, len(edges) - self_loops_removed - unique_edges)
        ),
        "dangling_nodes": int(sum(1 for neighbors in outgoing if not neighbors)),
    }
    return ordered_nodes, outgoing, stats


def pagerank_power_iteration(
    nodes: tuple[int, ...],
    edges: tuple[tuple[int, int], ...],
    *,
    directed: bool = True,
    damping: float = DEFAULT_DAMPING,
    max_iter: int = DEFAULT_MAX_ITER,
    tolerance: float = DEFAULT_TOL,
) -> tuple[list[tuple[int, float]], dict]:
    """标准 PageRank 幂迭代，悬挂节点质量均匀分摊，结果总和归一为 1。"""
    if not 0.0 < damping < 1.0:
        raise ValueError("damping 必须在 (0, 1) 内")
    if max_iter <= 0 or tolerance <= 0:
        raise ValueError("max_iter 与 tolerance 必须大于 0")
    ordered_nodes, outgoing, graph_stats = build_adjacency(nodes, edges, directed=directed)
    node_count = len(ordered_nodes)
    if node_count == 0:
        raise ValueError("PageRank 输入节点不能为空")
    if graph_stats["graph_edges"] == 0:
        scores = [1.0 / node_count] * node_count
        return list(zip(ordered_nodes, scores)), {
            **graph_stats,
            "nodes": node_count,
            "iterations": 0,
            "converged": True,
            "final_l1_delta": 0.0,
        }

    rank = [1.0 / node_count] * node_count
    dangling = tuple(index for index, neighbors in enumerate(outgoing) if not neighbors)
    delta = float("inf")
    converged = False
    iterations = 0
    for iteration in range(1, max_iter + 1):
        dangling_mass = math.fsum(rank[index] for index in dangling)
        base = ((1.0 - damping) + damping * dangling_mass) / node_count
        updated = [base] * node_count
        for source, neighbors in enumerate(outgoing):
            if not neighbors:
                continue
            contribution = damping * rank[source] / len(neighbors)
            for target in neighbors:
                updated[target] += contribution
        delta = math.fsum(abs(new - old) for new, old in zip(updated, rank))
        rank = updated
        iterations = iteration
        if delta < tolerance:
            converged = True
            break

    total = math.fsum(rank)
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError("PageRank 归一化失败")
    rank = [value / total for value in rank]
    if not all(math.isfinite(value) and value >= 0.0 for value in rank):
        raise RuntimeError("PageRank 出现非法分数")
    return list(zip(ordered_nodes, rank)), {
        **graph_stats,
        "nodes": node_count,
        "iterations": iterations,
        "converged": converged,
        "final_l1_delta": float(delta),
    }


def write_scores_parquet(tag: str, scores: list[tuple[int, float]]) -> Path:
    target = PARQUET_ROOT / tag / "ads" / "pagerank_scores"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "node_id": pa.array([int(node) for node, _ in scores], type=pa.int64()),
            "score": pa.array([float(score) for _, score in scores], type=pa.float64()),
        },
        schema=pa.schema(
            [
                pa.field("node_id", pa.int64(), nullable=False),
                pa.field("score", pa.float64(), nullable=False),
            ]
        ),
    )
    path = target / "part-00000.parquet"
    pq.write_table(table, str(path))
    return target


def write_top_csv(dataset: str, filename: str, ranked: list[tuple[int, float]]) -> Path:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    path = RESULTS_ROOT / filename
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "rank", "node_id", "score"])
        for rank, (node_id, score) in enumerate(ranked, start=1):
            writer.writerow([dataset, rank, int(node_id), repr(float(score))])
    return path


def run_dataset(
    dataset: str,
    *,
    livejournal_source: str = "parquet",
    damping: float = DEFAULT_DAMPING,
    max_iter: int = DEFAULT_MAX_ITER,
    tolerance: float = DEFAULT_TOL,
    topk: int = DEFAULT_TOPK,
) -> dict:
    if topk <= 0:
        raise ValueError("topk 必须大于 0")
    started = time.perf_counter()
    if dataset == "facebook":
        graph_input = load_facebook_input()
    elif dataset == "livejournal":
        graph_input = load_livejournal_input(livejournal_source)
    else:
        raise ValueError("不支持的数据集：%s" % dataset)

    scores, stats = pagerank_power_iteration(
        graph_input.nodes,
        graph_input.edges,
        directed=graph_input.directed,
        damping=damping,
        max_iter=max_iter,
        tolerance=tolerance,
    )
    ranked = sorted(scores, key=lambda item: (-item[1], item[0]))
    score_values = [score for _, score in scores]
    scores_sum = math.fsum(score_values)
    target = write_scores_parquet(graph_input.tag, scores)
    top_filename = "%s_pagerank_top%d.csv" % (graph_input.tag, topk)
    top_path = write_top_csv(graph_input.dataset, top_filename, ranked[:topk])
    summary_name = "%s_pagerank_summary" % graph_input.tag
    summary = {
        "dataset": graph_input.dataset,
        "tag": graph_input.tag,
        "graph_type": graph_input.graph_type,
        "scope": graph_input.scope,
        "sample_frac": graph_input.sample_frac,
        "sample_mode": graph_input.sample_mode,
        "visual_sample": graph_input.visual_sample,
        "input_kind": graph_input.input_kind,
        "input_view_id": graph_input.input_view_id,
        "input_paths": list(graph_input.input_paths),
        "scope_label": graph_input.scope_label,
        "algorithm": "power_iteration_pagerank",
        "implementation": "deterministic_python_power_iteration",
        "transition_semantics": (
            "无向边对称转移：每条无向边同时向两个端点提供转移路径"
            if not graph_input.directed
            else "有向边按 source→target 传播；反向边仅在原图存在时保留"
        ),
        "damping_factor": float(damping),
        "reset_probability": round(1.0 - float(damping), 12),
        "max_iterations": int(max_iter),
        "iterations": int(stats["iterations"]),
        "convergence_threshold": float(tolerance),
        "converged": bool(stats["converged"]),
        "final_l1_delta": float(stats["final_l1_delta"]),
        "dangling_nodes": int(stats["dangling_nodes"]),
        "dangling_node_policy": "悬挂节点质量按均匀分布分摊到全部节点",
        "self_loops_removed": int(stats["self_loops_removed"]),
        "duplicate_or_reverse_edges_removed": int(stats["duplicate_or_reverse_edges_removed"]),
        "nodes": int(len(graph_input.nodes)),
        "input_edge_rows": int(stats["input_edge_rows"]),
        "edges": int(stats["graph_edges"]),
        "score_normalization": "sum_to_one",
        "score_sum": float(scores_sum),
        "score_min": float(min(score_values)),
        "score_max": float(max(score_values)),
        "score_mean": float(scores_sum / len(score_values)),
        "top_node": {"node_id": int(ranked[0][0]), "score": float(ranked[0][1])},
        "scores_path": _logical_path(target),
        "top_csv": _logical_path(top_path),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "note": (
            "Facebook 按无向好友关系计算；得分只表示当前全图与当前参数下的相对中心性。"
            if dataset == "facebook"
            else "PageRank 仅在公开局部视图内计算；不得解释为 livejournal_e1 全样本或全图排名。"
            if graph_input.input_kind == "a_public_local_view"
            else "在 livejournal_e1 的 1% 边抽样有向图上计算；不得外推为 LiveJournal 全图结论。"
        ),
    }
    _write_json(RESULTS_ROOT / (summary_name + ".json"), summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="计算并保存节点级 PageRank")
    parser.add_argument("--dataset", choices=["all", "facebook", "livejournal"], default="all")
    parser.add_argument(
        "--livejournal-source",
        choices=["parquet", "auto", "view"],
        default="parquet",
        help="默认 parquet 强制读取完整 DWD；auto/view 仅用于明确接受展示视图回退的场景",
    )
    parser.add_argument(
        "--data-root",
        help="Parquet 根目录（data/parquet），也可传包含该目录的仓库根目录",
    )
    parser.add_argument("--damping", type=float, default=DEFAULT_DAMPING)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOL)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.data_root is not None:
        configure_data_root(args.data_root)
    datasets = ["facebook", "livejournal"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        summary = run_dataset(
            dataset,
            livejournal_source=args.livejournal_source,
            damping=args.damping,
            max_iter=args.max_iter,
            tolerance=args.tolerance,
            topk=args.topk,
        )
        print(
            "%s: %s 节点 / %s 边，%s 轮%s；max=%.10f，top=%s"
            % (
                dataset,
                summary["nodes"],
                summary["edges"],
                summary["iterations"],
                "，已收敛" if summary["converged"] else "，未达到阈值",
                summary["score_max"],
                summary["top_node"]["node_id"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
