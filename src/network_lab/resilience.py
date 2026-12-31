# -*- coding: utf-8 -*-
"""模块 2：关键节点与网络韧性。

在相同删除数量下比较四种节点失效策略对网络连通性和社区结构的影响：

1. degree      最高无向投影度数；
2. pagerank    最高 PageRank（同一无向投影，固定阻尼与迭代参数）；
3. bridge      社区桥接节点（跨社区邻居数、不同社区数、外连比例的固定加权规则）；
4. random      固定随机种子，至少 3 个独立种子。

口径（七人手册 6.2）：
- 连通性实验一律使用无向投影；Facebook 为全量好友图，LiveJournal 为
  有向关注关系的无向投影（正式实验在 livejournal_e1 的 1% 边抽样上进行）；
- 每次删除后重新计算连通分量，不沿用原始分量 ID；
- 删除比例 0% 只作基线，不运行任何策略；
- 并列一律按规范节点 ID 升序打破；四种策略删除节点数完全相同；
- 社区标签缺失时，社区桥接策略与社区拆分指标返回“不可计算”，
  不得用度数或随机值代替；
- 抽样最短路径使用固定地标对，同时报告可连通比例与有限路径均值。

本模块只读取清洗后的 DWD parquet（data/parquet/<tag>/edges|vertices）与
B 产出的节点级社区归属，不解析原始 SNAP 文件，也不修改其他模块的结果。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, deque
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd
import pyarrow.parquet as pq

from src.network_lab.framework import (
    DERIVED_PARQUET_ROOT,
    ModuleScope,
    write_module_summary,
)

try:  # python-louvain 用于在本机复算 Facebook 全图 Louvain 并与 B 汇总校验
    import community as community_louvain
except ImportError:  # pragma: no cover - 环境缺依赖时给出明确错误
    community_louvain = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET_DIR = PROJECT_ROOT / "data" / "parquet"
RESULTS_DIR = PROJECT_ROOT / "results"
RESILIENCE_DIR = RESULTS_DIR / "resilience"

SCHEMA_VERSION = "1.0"
MODULE = "resilience"
ALGORITHM_VERSION = "resilience-v1"

# 正式删除比例（0% 仅基线）
FRACTIONS = (0.0, 0.01, 0.05, 0.10, 0.20)
# 随机策略的独立种子（手册要求至少 3 个）
RANDOM_SEEDS = (20261230, 20261231, 20270101)
# PageRank 固定参数（与 C 模块节点指标层对齐前，在本模块内自算并标注来源）
PAGERANK_PARAMS = {"alpha": 0.85, "tol": 1e-6, "max_iter": 100}
# 固定地标：在地标上使用与删除实验独立的固定种子抽样
LANDMARK_SEED = 20261230
LANDMARK_COUNT = 12
# 展示视图上限（页面交互必须有节点/边上限）
VIEW_MAX_NODES = 420
VIEW_MAX_EDGES = 1400
# 高删除比例下仍为存活邻居保留名额，避免“删除后”视图在裁剪范围内全空
VIEW_NEIGHBOR_SLOTS = 200
# 对比视图生成的比例（0% 基线不生成前后对比）
VIEW_FRACTIONS = (0.01, 0.05, 0.10, 0.20)
VIEW_STRATEGIES = ("degree", "pagerank", "bridge", "random")
# 页面展示的随机种子（取第一个固定种子，其余种子仍写入 CSV）
VIEW_RANDOM_SEED = RANDOM_SEEDS[0]

STRATEGY_NAMES = {
    "degree": "最高度数",
    "pagerank": "最高 PageRank",
    "bridge": "社区桥接节点",
    "random": "随机删除",
}

# 桥接节点公开打分规则（写入 config，禁止临时挑选）：
#   bridge_score = 跨社区邻居数
#                + 连接到的不同社区数（不含自身社区）
#                + 外连邻居比例（跨社区邻居 / 度数）
# 分数降序、节点 ID 升序；孤立节点得分为 0。
BRIDGE_FORMULA = (
    "bridge_score = cross_community_neighbors + distinct_other_communities "
    "+ cross_community_neighbors / degree(degree>0 else 0)"
)


class MissingCommunityLabels(RuntimeError):
    """社区标签缺失：相关策略/指标必须显示不可计算，而不是用度数代替。"""


# ---------------------------------------------------------------------------
# 图读取（只读 DWD parquet；与 B 的 07 脚本使用同一输入层）
# ---------------------------------------------------------------------------

def _read_edges_frame(tag: str) -> pd.DataFrame:
    edges_dir = PARQUET_DIR / tag / "edges"
    if not edges_dir.is_dir():
        raise FileNotFoundError(
            "找不到边表目录 %s；请先运行 src/01_load.py 生成 %s"
            % (edges_dir, tag)
        )
    frame = pq.read_table(str(edges_dir), columns=["src", "dst"]).to_pandas()
    frame["src"] = frame["src"].astype("int64")
    frame["dst"] = frame["dst"].astype("int64")
    return frame


def _read_vertices(tag: str) -> set[int]:
    vertices_dir = PARQUET_DIR / tag / "vertices"
    if not vertices_dir.is_dir():
        return set()
    frame = pq.read_table(str(vertices_dir)).to_pandas()
    column = "node_id" if "node_id" in frame.columns else (
        "id" if "id" in frame.columns else frame.columns[0]
    )
    return {int(value) for value in frame[column].dropna().tolist()}


def load_undirected_graph(tag: str) -> tuple[nx.Graph, dict]:
    """读取 DWD 边表并构造无向简单投影。

    自环删除、端点规范为无序对、重复边去重；节点全集以 vertices 表为准
    （保留孤立节点），vertices 缺失时退化为边端点集合。
    """
    started = time.perf_counter()
    raw = _read_edges_frame(tag)
    input_rows = int(len(raw))

    self_loops = int((raw["src"] == raw["dst"]).sum())
    edges = raw.loc[raw["src"] != raw["dst"], ["src", "dst"]].copy()
    edges["u"] = edges[["src", "dst"]].min(axis=1)
    edges["v"] = edges[["src", "dst"]].max(axis=1)
    before_dedup = int(len(edges))
    edges = edges[["u", "v"]].drop_duplicates()
    duplicate_edges = before_dedup - int(len(edges))

    graph = nx.Graph()
    # 必须先按 parquet 行顺序加边、再补孤立节点：python-louvain 的社区发现
    # 对节点/邻接插入顺序敏感，先加排序节点会得到与 B 不同的划分。
    graph.add_edges_from(zip(edges["u"].tolist(), edges["v"].tolist()))
    vertices = _read_vertices(tag)
    if vertices:
        graph.add_nodes_from(sorted(vertices - set(graph.nodes)))
    else:
        vertices = set(graph.nodes)

    stats = {
        "input_edge_rows": input_rows,
        "self_loops_removed": self_loops,
        "duplicate_edges_removed": duplicate_edges,
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "load_seconds": round(time.perf_counter() - started, 3),
        "input_edges_path": "data/parquet/%s/edges" % tag,
        "input_vertices_path": "data/parquet/%s/vertices" % tag,
    }
    return graph, stats


# ---------------------------------------------------------------------------
# 节点指标与社区标签
# ---------------------------------------------------------------------------

def compute_pagerank(graph: nx.Graph) -> dict[int, float]:
    """固定参数的 PageRank（无向投影，weight=None 即无权）。"""
    if graph.number_of_nodes() == 0:
        return {}
    scores = nx.pagerank(
        graph,
        alpha=PAGERANK_PARAMS["alpha"],
        tol=PAGERANK_PARAMS["tol"],
        max_iter=PAGERANK_PARAMS["max_iter"],
        weight=None,
    )
    return {int(node): float(score) for node, score in scores.items()}


def compare_top20(
    ranking: list[int], expected: list[int], limit: int = 20
) -> dict:
    """纯函数：比较本模块 PR 排序与 C 已提交 Top20 的一致性。"""
    actual = ranking[:limit]
    expected = expected[:limit]
    first_mismatch = None
    for index, (a, b) in enumerate(zip(actual, expected), start=1):
        if a != b:
            first_mismatch = index
            break
    return {
        "compared": min(len(actual), len(expected)),
        "exact_match": actual == expected,
        "overlap": len(set(actual) & set(expected)),
        "first_mismatch_rank": first_mismatch,
    }


def load_unified_pagerank(tag: str, graph: nx.Graph) -> tuple[dict[int, float], dict]:
    """优先读取 C 统一节点指标层的 PageRank（data/parquet 分析层）。

    本地未生成该 parquet 时按模块固定参数自算，并与 C 已提交的 Top20 CSV 校验，
    校验结果随摘要落盘；缺失 C 产物时如实标记 available=False。
    """
    parquet_dir = PARQUET_DIR / tag / "ads" / "pagerank_scores"
    files = sorted(parquet_dir.glob("*.parquet")) if parquet_dir.is_dir() else []
    if files:
        frame = pq.read_table(str(parquet_dir), columns=["node_id", "score"]).to_pandas()
        scores = {int(row.node_id): float(row.score) for row in frame.itertuples()}
        source = {
            "source": "C 统一节点指标层 PageRank（08_pagerank_influence）",
            "parquet_dir": "data/parquet/%s/ads/pagerank_scores" % tag,
            "node_count": len(scores),
        }
        return scores, source

    scores = compute_pagerank(graph)
    source = {
        "source": "模块 2 自算 PageRank（networkx，固定参数）",
        "parameters": dict(PAGERANK_PARAMS),
        "top20_verification": verify_pagerank_top20(tag, scores),
    }
    return scores, source


def verify_pagerank_top20(tag: str, scores: dict[int, float]) -> dict:
    """与 C 提交的 results/<tag>_pagerank_top20.csv 做排序交叉校验。"""
    ranking = sorted(scores, key=lambda node: (-scores[node], node))
    csv_path = RESULTS_DIR / ("%s_pagerank_top20.csv" % tag)
    if not csv_path.is_file():
        return {"available": False, "reason": "缺少 %s" % csv_path.name}
    import pandas as _pd

    expected = _pd.read_csv(csv_path, encoding="utf-8-sig")["node_id"].astype(int).tolist()
    result = compare_top20(ranking, expected)
    result["available"] = True
    result["reference_file"] = "results/%s_pagerank_top20.csv" % tag
    result["note"] = "尾部少量差异通常来自收敛容差不同（本模块 tol=1e-6）"
    return result


def compute_louvain_labels(graph: nx.Graph, seed: int = 1) -> dict[int, str]:
    """用与 B 完全相同的 python-louvain 参数复算 Facebook 全图社区。"""
    if community_louvain is None:
        raise RuntimeError("未安装 python-louvain，无法复算 Louvain 社区")
    partition = community_louvain.best_partition(
        graph, random_state=seed, weight="weight"
    )
    return {int(node): str(group) for node, group in partition.items()}


def verify_facebook_louvain(labels: dict[int, str], graph: nx.Graph) -> dict:
    """与 B 已提交的汇总 JSON 交叉校验，任何不一致都必须暴露而不是继续使用。"""
    summary_path = RESULTS_DIR / "facebook_louvain_assignments_summary.json"
    expected = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    sizes = Counter(labels.values())
    modularity = community_louvain.modularity(labels, graph, weight="weight")
    checks = {
        "communities_match": len(sizes) == int(expected["communities"]),
        "largest_match": max(sizes.values()) == int(expected["largest_community"]),
        "modularity_match": abs(
            modularity - float(expected["modularity"])
        ) <= 1e-6,
        "computed_communities": len(sizes),
        "expected_communities": int(expected["communities"]),
        "computed_largest": max(sizes.values()),
        "expected_largest": int(expected["largest_community"]),
        "computed_modularity": round(modularity, 6),
        "expected_modularity": float(expected["modularity"]),
        "source_summary": "results/facebook_louvain_assignments_summary.json",
    }
    if not (
        checks["communities_match"]
        and checks["largest_match"]
        and checks["modularity_match"]
    ):
        raise RuntimeError("Facebook Louvain 复算结果与 B 汇总不一致：%s" % checks)
    return checks


def read_assignment_parquet(tag: str, algorithm: str) -> dict[int, str]:
    """读取 B 产出的节点级社区归属（分析层 parquet，不进 Git）。

    优先新公共约定 data/parquet/_derived/<tag>/ads/community_assignments/，
    兼容 B 现有 data/parquet/<tag>/ads/community_assignments/ 位置。
    """
    relative = Path("community_assignments") / ("algorithm=" + algorithm)
    candidates = [
        DERIVED_PARQUET_ROOT / tag / "ads" / relative,
        PARQUET_DIR / tag / "ads" / relative,
    ]
    directory = next(
        (path for path in candidates if path.is_dir() and list(path.glob("*.parquet"))),
        None,
    )
    if directory is None:
        raise MissingCommunityLabels(
            "缺少节点级社区归属（已查找 %s）；需先运行 B 的 04_community.py 与 "
            "07_community_core_assets.py" % " 或 ".join(str(path) for path in candidates)
        )
    files = sorted(directory.glob("*.parquet"))
    frame = pq.read_table(str(directory), columns=["node_id", "group_id"]).to_pandas()
    if frame["node_id"].duplicated().any():
        raise ValueError("%s 存在重复 node_id" % directory)
    return {
        int(row.node_id): str(row.group_id)
        for row in frame.itertuples(index=False)
    }


def get_community_labels(
    tag: str, graph: nx.Graph
) -> tuple[dict[int, str] | None, dict]:
    """返回节点社区标签与来源/校验信息；缺失时 labels=None（页面显示不可计算）。"""
    if tag == "facebook":
        labels = compute_louvain_labels(graph, seed=1)
        verification = verify_facebook_louvain(labels, graph)
        source = {
            "algorithm": "louvain",
            "implementation": "python-louvain best_partition",
            "seed": 1,
            "source": "module2_recomputed_verified_by_results/facebook_louvain_assignments_summary.json",
            "verification": verification,
        }
        return labels, source

    # livejournal_e1：使用 B 的 GraphFrames LPA 节点归属
    try:
        labels = read_assignment_parquet(tag, "lpa")
    except MissingCommunityLabels:
        return None, {
            "algorithm": "lpa",
            "source": "data/parquet/%s/ads/community_assignments/algorithm=lpa" % tag,
            "available": False,
            "reason": "B 的 LPA 节点归属尚未生成",
        }
    if set(labels) != set(graph.nodes):
        missing = len(set(graph.nodes) - set(labels))
        raise ValueError("LPA 归属未覆盖全部节点，缺失 %d 个" % missing)
    return labels, {
        "algorithm": "lpa",
        "implementation": "graphframes_label_propagation",
        "source": "data/parquet/%s/ads/community_assignments/algorithm=lpa" % tag,
        "available": True,
    }


# ---------------------------------------------------------------------------
# 删除节点选择（四种策略，相同数量，并列按节点 ID 升序）
# ---------------------------------------------------------------------------

def removed_count(total_nodes: int, fraction: float) -> int:
    """删除节点数：四舍五入（半值向上），四种策略使用同一函数保证数量相同。"""
    if fraction <= 0:
        return 0
    return int(total_nodes * fraction + 0.5)


def degree_ranking(graph: nx.Graph) -> list[int]:
    degrees = dict(graph.degree())
    return sorted(graph.nodes, key=lambda node: (-degrees[node], node))


def pagerank_ranking(graph: nx.Graph, scores: dict[int, float]) -> list[int]:
    return sorted(graph.nodes, key=lambda node: (-scores[node], node))


def bridge_scores(
    graph: nx.Graph, labels: dict[int, str] | None
) -> dict[int, float]:
    if labels is None:
        raise MissingCommunityLabels("社区桥接策略需要节点级社区标签")
    scores: dict[int, float] = {}
    for node in graph.nodes:
        own = labels.get(node)
        neighbor_labels = [labels[nb] for nb in graph.neighbors(node) if nb in labels]
        degree = len(neighbor_labels)
        cross = sum(1 for group in neighbor_labels if group != own)
        distinct = len({group for group in neighbor_labels if group != own})
        ratio = cross / degree if degree else 0.0
        scores[node] = cross + distinct + ratio
    return scores


def bridge_ranking(graph: nx.Graph, labels: dict[int, str] | None) -> list[int]:
    scores = bridge_scores(graph, labels)
    return sorted(graph.nodes, key=lambda node: (-scores[node], node))


def random_ranking(graph: nx.Graph, seed: int) -> list[int]:
    """固定种子的均匀随机排列；并列/顺序由随机排列唯一决定。"""
    import random

    nodes = sorted(graph.nodes)
    random.Random(seed).shuffle(nodes)
    return nodes


def select_nodes(ranking: list[int], count: int) -> list[int]:
    return ranking[:count]


# ---------------------------------------------------------------------------
# 实验指标（每次删除后重新计算连通分量）
# ---------------------------------------------------------------------------

def choose_landmarks(graph: nx.Graph, count: int = LANDMARK_COUNT) -> list[int]:
    """固定地标：在基线最大连通分量内按固定种子均匀抽样。

    边抽样大图（livejournal_e1）存在大量小分量，若在全图随机抽地标，
    基线可达对会趋近于 0，路径指标失去区分度；因此地标只从主连通分量抽取，
    并在所有删除实验中保持固定。
    """
    import random

    if graph.number_of_nodes() <= count:
        return sorted(graph.nodes)
    largest_component = max(nx.connected_components(graph), key=len)
    pool = sorted(largest_component)
    if len(pool) <= count:
        return pool
    return sorted(random.Random(LANDMARK_SEED).sample(pool, count))


def _component_map(graph: nx.Graph) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for component_id, component in enumerate(nx.connected_components(graph)):
        for node in component:
            mapping[node] = component_id
    return mapping


def landmark_pair_distances(
    graph: nx.Graph, landmarks: list[int]
) -> dict[tuple[int, int], int | None]:
    """固定地标对之间的最短距离；不可达为 None。

    每个地标做一次提前终止的 BFS：所有其余地标都被发现后立即停止，
    避免在 1% 抽样大图上遍历无关区域。
    """
    targets = set(landmarks)
    results: dict[tuple[int, int], int | None] = {}
    for source in landmarks:
        if source not in graph:
            for target in landmarks:
                if target != source:
                    results[(min(source, target), max(source, target))] = None
            continue
        distance = {source: 0}
        queue = deque([source])
        found = {source}
        while queue and len(found) < len(targets):
            node = queue.popleft()
            next_distance = distance[node] + 1
            for neighbor in graph.neighbors(node):
                if neighbor not in distance:
                    distance[neighbor] = next_distance
                    if neighbor in targets:
                        found.add(neighbor)
                    queue.append(neighbor)
        for target in landmarks:
            if target == source:
                continue
            key = (min(source, target), max(source, target))
            results[key] = distance.get(target)
    return results


def evaluate_deletion(
    graph: nx.Graph,
    removed: list[int],
    labels: dict[int, str] | None,
    landmarks: list[int],
) -> dict:
    """删除节点后重算全部韧性指标；不修改传入的原始图。"""
    started = time.perf_counter()
    removed_set = set(removed)
    remaining_graph = graph.subgraph(
        [node for node in graph.nodes if node not in removed_set]
    ).copy()

    remaining_nodes = remaining_graph.number_of_nodes()
    if remaining_nodes == 0:
        return {
            "remaining_nodes": 0,
            "largest_cc_nodes": 0,
            "largest_cc_ratio": 0.0,
            "effective_nodes": 0,
            "communities_evaluated": 0,
            "communities_split": 0,
            "community_split_ratio": None,
            "landmark_pairs_total": len(list(combinations(landmarks, 2))),
            "landmark_pairs_reachable": 0,
            "reachable_pair_ratio": 0.0,
            "finite_path_mean": None,
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "empty_state": "全部节点已删除",
        }

    components = list(nx.connected_components(remaining_graph))
    largest_size = max(len(component) for component in components)
    component_of = _component_map(remaining_graph)

    # 社区拆分：原社区在剩余节点中跨越多个连通分量即记为被拆分
    if labels is None:
        communities_evaluated = None
        communities_split = None
        split_ratio = None
    else:
        remaining_labels: dict[str, list[int]] = {}
        for node in remaining_graph.nodes:
            group = labels.get(node)
            if group is not None:
                remaining_labels.setdefault(group, []).append(node)
        evaluated = 0
        split = 0
        for members in remaining_labels.values():
            evaluated += 1
            if len({component_of[node] for node in members}) > 1:
                split += 1
        communities_evaluated = evaluated
        communities_split = split
        split_ratio = round(split / evaluated, 6) if evaluated else None

    # 抽样路径：固定地标对，分母包含被删除或不可达的地标对
    planned_pairs = list(combinations(landmarks, 2))
    distances = landmark_pair_distances(remaining_graph, landmarks)
    finite = [value for value in distances.values() if value is not None]
    reachable = len(finite)
    finite_mean = round(sum(finite) / reachable, 4) if reachable else None

    return {
        "remaining_nodes": int(remaining_nodes),
        "largest_cc_nodes": int(largest_size),
        "largest_cc_ratio": round(largest_size / remaining_nodes, 6),
        "effective_nodes": int(largest_size),
        "communities_evaluated": communities_evaluated,
        "communities_split": communities_split,
        "community_split_ratio": split_ratio,
        "landmark_pairs_total": len(planned_pairs),
        "landmark_pairs_reachable": reachable,
        "reachable_pair_ratio": round(reachable / len(planned_pairs), 6)
        if planned_pairs
        else None,
        "finite_path_mean": finite_mean,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# 前后对比展示视图（同坐标、节点/边有上限、明确为裁剪视图）
# ---------------------------------------------------------------------------

def build_comparison_view(
    graph: nx.Graph,
    ranking: list[int],
    count: int,
    labels: dict[int, str] | None,
    strategy: str,
    fraction: float,
    seed: int | None,
    layout_seed: int = 7,
) -> dict:
    """构造删除前后同一坐标的裁剪视图。

    展示被删集合中按策略排序的前若干节点及其邻居（受节点/边上限约束），
    不代表全图；JSON 由页面直接绘制，before/after 复用同一组坐标。
    """
    removed_shown = ranking[:count][: VIEW_MAX_NODES - VIEW_NEIGHBOR_SLOTS]
    removed_set = set(removed_shown)

    neighbor_pool: set[int] = set()
    for node in removed_shown:
        neighbor_pool.update(graph.neighbors(node))
    neighbor_pool.difference_update(removed_set)

    # 邻居按固定种子均匀抽取，避免按 ID 截断导致视图集中在低 ID 子图
    import random

    pool = sorted(neighbor_pool)
    capacity = max(0, VIEW_MAX_NODES - len(removed_shown))
    if len(pool) > capacity:
        keep_neighbors = sorted(random.Random(layout_seed).sample(pool, capacity))
    else:
        keep_neighbors = pool
    kept_nodes = set(removed_shown) | set(keep_neighbors)
    view_graph = graph.subgraph(kept_nodes)

    # 边数超上限时：先按被删节点轮询保留其关联边（每个被删节点都有代表），
    # 再用其余边按确定性顺序补足；不能简单按端点 ID 截断。
    all_edges = sorted(view_graph.edges())
    incident_buckets: dict[int, list[tuple[int, int]]] = {}
    for edge in all_edges:
        u, v = edge
        owner = u if u in removed_set else (v if v in removed_set else None)
        if owner is not None:
            incident_buckets.setdefault(owner, []).append(edge)
    buckets = [sorted(edges) for edges in incident_buckets.values() if edges]
    selected_edges: list[tuple[int, int]] = []
    while any(buckets) and len(selected_edges) < VIEW_MAX_EDGES:
        for bucket in buckets:
            if bucket:
                selected_edges.append(bucket.pop(0))
                if len(selected_edges) >= VIEW_MAX_EDGES:
                    break
    selected_set = set(selected_edges)
    for edge in all_edges:
        if len(selected_edges) >= VIEW_MAX_EDGES:
            break
        if edge not in selected_set:
            selected_edges.append(edge)
    edges = selected_edges
    view_graph = nx.Graph(edges)
    for node in kept_nodes:
        if node not in view_graph:
            view_graph.add_node(node)

    positions = nx.spring_layout(
        view_graph, seed=layout_seed, iterations=120, weight=None
    )

    def node_record(node):
        record = {
            "id": str(node),
            "removed": node in removed_set,
            "x": round(float(positions[node][0]), 5),
            "y": round(float(positions[node][1]), 5),
        }
        if labels is not None and node in labels:
            record["community"] = labels[node]
        return record

    nodes = [node_record(node) for node in sorted(view_graph.nodes)]
    edge_records = [
        {"source": str(u), "target": str(v), "removed_edge": u in removed_set or v in removed_set}
        for u, v in edges
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE,
        "dataset": graph.graph.get("dataset"),
        "tag": graph.graph.get("tag"),
        "strategy": strategy,
        "strategy_name": STRATEGY_NAMES[strategy],
        "seed": seed,
        "fraction": fraction,
        "removed_total": count,
        "removed_shown": len(removed_shown),
        "layout_seed": layout_seed,
        "selection_rule": (
            "被删节点按策略排序取前 %d 个（高比例时为邻居预留 %d 个名额），"
            "邻居以固定种子均匀抽取至节点上限 %d；边上限 %d，"
            "优先轮询保留被删节点的关联边再补足其余边；为展示裁剪视图，不代表全图"
            % (
                len(removed_shown),
                VIEW_NEIGHBOR_SLOTS,
                VIEW_MAX_NODES,
                VIEW_MAX_EDGES,
            )
        ),
        "nodes": nodes,
        "edges": edge_records,
    }


# ---------------------------------------------------------------------------
# 实验编排与结果落盘
# ---------------------------------------------------------------------------

def _view_filename(strategy: str, fraction: float, seed: int | None) -> str:
    frac_text = ("%g" % fraction).replace(".", "p")
    if strategy == "random":
        return "%s_%s_seed%d.json" % (strategy, frac_text, seed)
    return "%s_%s.json" % (strategy, frac_text)


def run_dataset(tag: str) -> dict:
    """在一个 tag 上跑完整实验矩阵并写出 config / experiments / views。"""
    started = time.perf_counter()
    graph, load_stats = load_undirected_graph(tag)
    graph.graph["dataset"] = "facebook" if tag == "facebook" else "livejournal"
    graph.graph["tag"] = tag

    n_nodes = graph.number_of_nodes()
    landmarks = choose_landmarks(graph)
    scores, pagerank_source = load_unified_pagerank(tag, graph)
    labels, community_source = get_community_labels(tag, graph)

    degree_order = degree_ranking(graph)
    pagerank_order = pagerank_ranking(graph, scores)
    try:
        bridge_order = bridge_ranking(graph, labels)
        bridge_available = True
        bridge_error = None
    except MissingCommunityLabels as exc:
        bridge_order = []
        bridge_available = False
        bridge_error = str(exc)
    random_orders = {seed: random_ranking(graph, seed) for seed in RANDOM_SEEDS}

    rows = []

    def add_row(strategy, seed, fraction, count, removed, metrics):
        rows.append({
            "dataset": graph.graph["dataset"],
            "tag": tag,
            "strategy": strategy,
            "seed": "" if seed is None else seed,
            "fraction": fraction,
            "removed_count": count,
            **metrics,
        })

    # 0% 基线：只计算一次，不运行策略
    baseline_metrics = evaluate_deletion(graph, [], labels, landmarks)
    add_row("baseline", None, 0.0, 0, [], baseline_metrics)

    rankings = {
        "degree": (degree_order, None),
        "pagerank": (pagerank_order, None),
        "bridge": (bridge_order if bridge_available else [], None),
    }

    view_dir = RESILIENCE_DIR / tag / "views"
    view_dir.mkdir(parents=True, exist_ok=True)
    for old in view_dir.glob("*.json"):
        old.unlink()

    for fraction in FRACTIONS[1:]:
        count = removed_count(n_nodes, fraction)
        for strategy in ("degree", "pagerank", "bridge"):
            if strategy == "bridge" and not bridge_available:
                continue
            order, _ = rankings[strategy]
            removed = select_nodes(order, count)
            metrics = evaluate_deletion(graph, removed, labels, landmarks)
            add_row(strategy, None, fraction, count, removed, metrics)
            if fraction in VIEW_FRACTIONS:
                view = build_comparison_view(
                    graph, order, count, labels, strategy, fraction, None
                )
                (view_dir / _view_filename(strategy, fraction, None)).write_text(
                    json.dumps(view, ensure_ascii=False), encoding="utf-8"
                )

        for seed in RANDOM_SEEDS:
            order = random_orders[seed]
            removed = select_nodes(order, count)
            metrics = evaluate_deletion(graph, removed, labels, landmarks)
            add_row("random", seed, fraction, count, removed, metrics)
            if fraction in VIEW_FRACTIONS and seed == VIEW_RANDOM_SEED:
                view = build_comparison_view(
                    graph, order, count, labels, "random", fraction, seed
                )
                (view_dir / _view_filename("random", fraction, seed)).write_text(
                    json.dumps(view, ensure_ascii=False), encoding="utf-8"
                )

    experiments = pd.DataFrame(rows)

    # 统一结果信封（contracts/network-module-result-v1.schema.json）
    scope = ModuleScope.from_tag(tag)
    if tag == "facebook":
        scope = replace(scope, graph_type="undirected")
    else:
        # 输入 summary 记录的是有向关注图；本模块的连通性实验对象是无向简单投影
        scope = replace(scope, graph_type="undirected_projection")

    status = "success"
    limitations = [
        "连通性实验在无向简单投影上进行，不能表述为有向强连通结论。",
        "最短路径为固定地标对的抽样近似，可连通比例与有限路径均值必须同时阅读。",
        "前后对比图是受节点/边上限约束的裁剪视图，只展示被删节点前缀及其邻居。",
    ]
    pr_verification = pagerank_source.get("top20_verification") or {}
    if pr_verification.get("available"):
        limitations.append(
            "PageRank 为本模块按固定参数在同一无向投影上自算，已与 C 提交的 "
            "Top20 交叉校验：重合 %s/20、完全一致=%s（尾部差异来自收敛容差）。"
            % (
                pr_verification.get("overlap"),
                "是" if pr_verification.get("exact_match") else "否",
            )
        )
    elif "parquet_dir" in pagerank_source:
        limitations.append("PageRank 读取 C 统一节点指标层 parquet（%s）。"
                           % pagerank_source.get("parquet_dir"))
    else:
        limitations.append(
            "PageRank 为本模块按固定参数自算；未找到 C 的统一节点指标或 Top20 校验文件。"
        )
    if tag == "livejournal_e1":
        limitations.append(
            "本结果仅适用于 livejournal_e1 的 1% 边抽样，不代表 LiveJournal 全量。"
        )
        limitations.append(
            "1%% 边抽样的无向投影高度碎片化：基线最大连通分量仅占 "
            "%.1f%%（%s/%s 节点），地标对路径指标只反映主连通分量内部的韧性。"
            % (
                baseline_metrics["largest_cc_ratio"] * 100,
                baseline_metrics["largest_cc_nodes"],
                n_nodes,
            )
        )
    if not bridge_available:
        status = "partial"
        limitations.append("社区桥接策略与社区拆分指标因缺少节点级社区标签未运行。")

    parameters = {
        "fractions": list(FRACTIONS),
        "removed_count_rule": "int(nodes * fraction + 0.5)，四舍五入；四策略同数量",
        "random_seeds": list(RANDOM_SEEDS),
        "pagerank": PAGERANK_PARAMS,
        "bridge_formula": BRIDGE_FORMULA,
        "tie_breaker": "node_id_ascending",
        "landmark_seed": LANDMARK_SEED,
        "landmark_count": LANDMARK_COUNT,
        "landmark_rule": "基线最大连通分量内按 landmark_seed 均匀抽样，实验全程固定",
        "landmark_ids": landmarks,
        "view_max_nodes": VIEW_MAX_NODES,
        "view_max_edges": VIEW_MAX_EDGES,
        "view_neighbor_slots": VIEW_NEIGHBOR_SLOTS,
        "layout_seed": 7,
    }

    result_payload = {
        "experiment_count": len(rows),
        "baseline": baseline_metrics,
        "community_source": community_source,
        "pagerank_source": pagerank_source,
        "runtime_seconds_total": round(time.perf_counter() - started, 3),
        "files": {
            "summary": "results/resilience/%s_summary.json" % tag,
            "experiments": "results/resilience/%s_experiments.csv" % tag,
            "views_dir": "results/resilience/%s/views" % tag,
        },
    }

    RESILIENCE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESILIENCE_DIR / ("%s_experiments.csv" % tag)
    experiments.to_csv(csv_path, index=False, encoding="utf-8-sig")
    summary_path, payload = write_module_summary(
        module=MODULE,
        tag=tag,
        scope=scope,
        parameters=parameters,
        input_info=load_stats,
        result=result_payload,
        limitations=limitations,
        script="src/network_lab/resilience.py",
        status=status,
    )
    return {
        "summary": payload,
        "summary_path": summary_path,
        "experiments": experiments,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="模块 2 网络韧性实验")
    parser.add_argument(
        "--dataset",
        choices=["facebook", "livejournal_e1"],
        default="facebook",
        help="facebook=全量好友图；livejournal_e1=LiveJournal 1% 边抽样无向投影",
    )
    args = parser.parse_args(argv)
    result = run_dataset(args.dataset)
    experiments = result["experiments"]
    print(
        "完成 %s：%d 行实验，status=%s，总耗时 %.1f 秒"
        % (
            args.dataset,
            len(experiments),
            result["summary"]["status"],
            result["summary"]["result"]["runtime_seconds_total"],
        )
    )
    print("结果文件：%s" % result["summary_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
