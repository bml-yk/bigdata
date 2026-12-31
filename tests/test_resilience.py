# -*- coding: utf-8 -*-
"""模块 2 网络韧性的人工小图测试。

覆盖手册要求：星形图删中心、双团单桥识别、链式地标路径、
四策略删除数量一致、随机种子可复现、空图/全删边界、社区标签缺失不可计算。
"""
import json
import sys
from pathlib import Path

import networkx as nx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.network_lab import resilience as r  # noqa: E402


def _star():
    graph = nx.Graph()
    graph.add_edges_from((0, leaf) for leaf in range(1, 7))
    return graph


def _two_cliques_bridge():
    graph = nx.Graph()
    clique_a = [0, 1, 2, 3]
    clique_b = [4, 5, 6, 7]
    for clique in (clique_a, clique_b):
        for i in clique:
            for j in clique:
                if i < j:
                    graph.add_edge(i, j)
    graph.add_edge(3, 4)  # 唯一桥
    labels = {node: "A" for node in clique_a}
    labels.update({node: "B" for node in clique_b})
    return graph, labels


def _chain():
    graph = nx.Graph()
    graph.add_edges_from([(i, i + 1) for i in range(5)])
    return graph


# ---------------------------------------------------------------------------
# 正常图：策略识别与指标重算
# ---------------------------------------------------------------------------

def test_star_degree_strategy_removes_center_and_splits():
    graph = _star()
    ranking = r.degree_ranking(graph)
    assert ranking[0] == 0  # 中心节点
    removed = ranking[:1]
    metrics = r.evaluate_deletion(graph, removed, None, [0, 1])
    assert metrics["remaining_nodes"] == 6
    assert metrics["largest_cc_nodes"] == 1  # 叶子各自孤立
    assert metrics["largest_cc_ratio"] == round(1 / 6, 6)
    assert metrics["effective_nodes"] == 1


def test_bridge_strategy_prefers_single_bridge_node():
    graph, labels = _two_cliques_bridge()
    ranking = r.bridge_ranking(graph, labels)
    # 桥两端 3、4 的桥接分数相同，并列按节点 ID 升序
    assert ranking[0] in (3, 4)
    assert set(ranking[:2]) == {3, 4}
    metrics = r.evaluate_deletion(graph, [3], labels, [0, 4])
    # 删除 3 后两个团断开：剩余 7 节点，最大分量为 B 团 4 节点
    assert metrics["largest_cc_nodes"] == 4
    assert metrics["remaining_nodes"] == 7
    assert metrics["communities_evaluated"] == 2
    # 两个社区各自仍保持内部连通，因此“被拆分的社区数”为 0
    assert metrics["communities_split"] == 0
    assert metrics["community_split_ratio"] == 0.0


def test_community_split_when_articulation_removed_inside_community():
    # 社区 A 是链 0-1-2-3，节点 3 再以唯一桥接到社区 B 团
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
    clique_b = [4, 5, 6, 7]
    for i in clique_b:
        for j in clique_b:
            if i < j:
                graph.add_edge(i, j)
    graph.add_edge(3, 4)
    labels = {node: "A" for node in [0, 1, 2, 3]}
    labels.update({node: "B" for node in clique_b})

    # 删除社区 A 内部的关节节点 1：A 被拆成 {0} 与 {2,3} 两个分量
    metrics = r.evaluate_deletion(graph, [1], labels, [0, 4])
    assert metrics["communities_evaluated"] == 2
    assert metrics["communities_split"] == 1
    assert metrics["community_split_ratio"] == 0.5


def test_chain_landmark_paths_report_reachability_and_mean():
    graph = _chain()
    landmarks = [0, 2, 5]
    # 完整链路上的距离
    distances = r.landmark_pair_distances(graph, landmarks)
    assert distances[(0, 2)] == 2
    assert distances[(2, 5)] == 3
    assert distances[(0, 5)] == 5
    # 删除非地标中间节点 2：只剩 (3,5) 可达，距离 2
    deletion_landmarks = [0, 3, 5]
    metrics = r.evaluate_deletion(graph, [2], None, deletion_landmarks)
    assert metrics["landmark_pairs_total"] == 3
    assert metrics["landmark_pairs_reachable"] == 1
    assert metrics["reachable_pair_ratio"] == pytest.approx(1 / 3)
    assert metrics["finite_path_mean"] == 2.0


def test_choose_landmarks_stays_in_largest_component():
    graph = nx.Graph()
    graph.add_edges_from((0, i) for i in range(1, 9))  # 9 节点主分量
    graph.add_nodes_from(range(100, 120))  # 20 个孤立节点
    landmarks = r.choose_landmarks(graph, count=5)
    assert len(landmarks) == 5
    assert all(node <= 8 for node in landmarks)
    assert landmarks == sorted(landmarks)
    # 固定种子可复现
    assert r.choose_landmarks(graph, count=5) == landmarks


def test_compare_top20_reports_overlap_and_first_mismatch():
    actual = [1, 2, 3, 4, 5]
    expected = [1, 2, 4, 3, 5]
    result = r.compare_top20(actual, expected, limit=5)
    assert result["exact_match"] is False
    assert result["overlap"] == 5
    assert result["first_mismatch_rank"] == 3
    assert r.compare_top20(actual, actual, limit=5)["exact_match"] is True


def test_page_rank_strategy_ranks_star_center_first():
    graph = _star()
    scores = r.compute_pagerank(graph)
    ranking = r.pagerank_ranking(graph, scores)
    assert ranking[0] == 0
    assert scores[0] > scores[1]


def test_pagerank_is_normalized_and_isolated_nodes_get_uniform_mass():
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2])  # 全为悬挂/孤立节点
    scores, meta = r.pagerank_with_metadata(graph)
    assert sum(scores.values()) == pytest.approx(1.0)
    assert all(abs(value - 1 / 3) < 1e-12 for value in scores.values())
    assert meta["dangling_nodes"] == 3
    assert meta["converged"] is True
    assert meta["implementation"] == "numpy_power_iteration_on_experiment_graph"


def test_pagerank_empty_graph_returns_empty():
    scores, meta = r.pagerank_with_metadata(nx.Graph())
    assert scores == {}
    assert meta["nodes"] == 0


def test_c_pagerank_scope_gating_rejects_directed_graph():
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2)])
    directed_summary = {"graph_type": "directed", "nodes": 3, "edges": 2}
    same, reason = r.scope_matches_c_pagerank(directed_summary, graph)
    assert same is False
    assert "directed" in reason
    undirected_summary = {"graph_type": "undirected", "nodes": 3, "edges": 2}
    same, reason = r.scope_matches_c_pagerank(undirected_summary, graph)
    assert same is True
    missing = r.scope_matches_c_pagerank(None, graph)
    assert missing[0] is False


def test_four_strategies_remove_exactly_same_count():
    graph, labels = _two_cliques_bridge()
    count = r.removed_count(graph.number_of_nodes(), 0.2)
    assert count == 2
    rankings = [
        r.degree_ranking(graph),
        r.pagerank_ranking(graph, r.compute_pagerank(graph)),
        r.bridge_ranking(graph, labels),
        r.random_ranking(graph, r.RANDOM_SEEDS[0]),
    ]
    for ranking in rankings:
        assert len(ranking) == graph.number_of_nodes()
        assert len(set(ranking)) == graph.number_of_nodes()
        assert len(ranking[:count]) == count
    # 相同删除数量必须与四舍五入规则一致
    assert r.removed_count(4039, 0.01) == 40
    assert r.removed_count(4039, 0.20) == 808
    assert r.removed_count(853397, 0.01) == 8534


def test_random_strategy_is_reproducible_with_seed():
    graph = _star()
    first = r.random_ranking(graph, 20261230)
    second = r.random_ranking(graph, 20261230)
    other = r.random_ranking(graph, 20261231)
    assert first == second
    assert first != other
    # 随机策略必须覆盖全部节点且无重复
    assert sorted(first) == list(range(7))


# ---------------------------------------------------------------------------
# 边界与错误输入
# ---------------------------------------------------------------------------

def test_empty_graph_and_all_nodes_removed_have_explicit_state():
    empty = nx.Graph()
    metrics = r.evaluate_deletion(empty, [], None, [])
    assert metrics["remaining_nodes"] == 0
    assert metrics["largest_cc_nodes"] == 0
    assert metrics["empty_state"] == "全部节点已删除"

    graph = _star()
    all_nodes = list(graph.nodes)
    metrics = r.evaluate_deletion(graph, all_nodes, None, [0, 1])
    assert metrics["remaining_nodes"] == 0
    assert metrics["landmark_pairs_total"] == 1
    assert metrics["landmark_pairs_reachable"] == 0
    assert metrics["reachable_pair_ratio"] == 0.0
    assert metrics["finite_path_mean"] is None


def test_missing_community_labels_are_not_replaced_by_degree():
    graph = _star()
    with pytest.raises(r.MissingCommunityLabels):
        r.bridge_ranking(graph, None)
    # 标签缺失时其余指标仍可计算，社区字段为 None（页面显示不可计算）
    metrics = r.evaluate_deletion(graph, [0], None, [0, 1])
    assert metrics["community_split_ratio"] is None
    assert metrics["communities_evaluated"] is None


def test_bridge_score_formula_is_deterministic():
    graph, labels = _two_cliques_bridge()
    first = r.bridge_scores(graph, labels)
    second = r.bridge_scores(graph, labels)
    assert first == second
    # 桥节点 3、4 分数相同（各 1 个跨团邻居，度数 4）
    assert first[3] == first[4]
    assert first[3] > first[0]


def test_comparison_view_keeps_shared_coordinates_and_caps():
    graph, labels = _two_cliques_bridge()
    ranking = r.bridge_ranking(graph, labels)
    view = r.build_comparison_view(graph, ranking, 1, labels, "bridge", 0.05, None)
    payload = json.loads(json.dumps(view, ensure_ascii=False))  # 必须可序列化
    assert payload["removed_total"] == 1
    assert payload["removed_shown"] == 1
    assert payload["removed_shown"] <= r.VIEW_MAX_NODES
    assert len(payload["edges"]) <= r.VIEW_MAX_EDGES
    positions = {node["id"]: (node["x"], node["y"]) for node in payload["nodes"]}
    assert all(math_finite(value) for pair in positions.values() for value in pair)
    removed_ids = {node["id"] for node in payload["nodes"] if node["removed"]}
    assert removed_ids == {"3"}
    # 被删桥节点的关联边必须保留在裁剪视图中，且删除边有标记
    edge_pairs = {(edge["source"], edge["target"]) for edge in payload["edges"]}
    assert any("3" in pair for pair in edge_pairs)
    assert any(
        edge["removed_edge"]
        for edge in payload["edges"]
        if "3" in (edge["source"], edge["target"])
    )


def math_finite(value):
    import math
    return math.isfinite(value)
