# -*- coding: utf-8 -*-
"""模块 4 社交关系聚集特征：算法、边界、输出与页面测试。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import networkx as nx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import dashboard_ui as ui  # noqa: E402
from src.dashboard_pages import aggregation as page  # noqa: E402
from src.network_lab import aggregation as module  # noqa: E402
from src.network_lab.framework import validate_result_envelope  # noqa: E402


def test_triangle_and_clustering_on_triangle_cycle_star_and_isolated():
    triangle = nx.Graph([(1, 2), (2, 3), (3, 1)])
    result = module.triangle_and_clustering(triangle)
    assert result["triangle_count"] == 1
    assert result["average_local_clustering"] == 1.0
    assert result["global_transitivity"] == 1.0
    assert result["nodes_with_triangles"] == 3

    cycle = nx.Graph([(1, 2), (2, 3), (3, 4), (4, 1)])
    cycle_result = module.triangle_and_clustering(cycle)
    assert cycle_result["triangle_count"] == 0
    assert cycle_result["average_local_clustering"] == 0.0

    star = nx.Graph([(0, 1), (0, 2), (0, 3)])
    star_result = module.triangle_and_clustering(star)
    assert star_result["triangle_count"] == 0
    assert star_result["average_local_clustering"] == 0.0

    triangle.add_node(4)
    isolated_result = module.triangle_and_clustering(triangle)
    assert isolated_result["triangle_count"] == 1
    assert math.isclose(
        isolated_result["average_local_clustering"], 0.75
    )
    assert isolated_result["local_clustering"][4] == 0.0


def test_reciprocity_separates_reciprocal_pairs_and_one_way_edges():
    result = module.reciprocity_metrics(
        [(1, 2), (2, 1), (1, 3), (1, 1), (1, 2)]
    )
    assert result["directed_edges"] == 3
    assert result["reciprocal_ordered_edges"] == 2
    assert result["reciprocal_pairs"] == 1
    assert result["unique_unordered_pairs"] == 2
    assert math.isclose(result["rate"], 2 / 3)
    assert math.isclose(result["pair_share"], 1 / 2)
    assert "自环已删除" in result["formula"]


def test_degree_assortativity_uses_explicit_degree_definition():
    path = nx.Graph([(1, 2), (2, 3)])
    result = module.undirected_degree_assortativity(path)
    assert math.isclose(result["value"], -1.0)
    constant = nx.Graph([(1, 2), (2, 3), (3, 1)])
    assert module.undirected_degree_assortativity(constant)["value"] is None

    directed = nx.DiGraph([(1, 2), (3, 1), (2, 4), (4, 2)])
    directed_result = module.directed_degree_assortativity(directed)
    assert directed_result["edge_observations"] == 4
    assert "入度+出度" in directed_result["definition"]


def test_known_two_community_density_and_cross_community_share():
    nodes = [1, 2, 3, 4, 5]
    labels = {1: "A", 2: "A", 3: "A", 4: "B", 5: "B"}
    undirected = [
        (1, 2), (1, 3), (2, 3),
        (4, 5),
        (3, 4),
    ]
    summary, rows, pairs = module.community_connection_metrics(
        nodes,
        labels=labels,
        directed_edges=[],
        undirected_edges=undirected,
        directed=False,
        top_communities=10,
    )
    assert summary["undirected_internal_edges"] == 4
    assert summary["undirected_cross_community_edges"] == 1
    assert summary["undirected_total_edges"] == 5
    assert math.isclose(summary["undirected_cross_community_share"], 0.2)
    assert math.isclose(summary["overall_undirected_density"], 1.0)
    assert summary["directed_internal_edges"] is None
    by_community = {row["community_id"]: row for row in rows}
    assert by_community["A"]["undirected_density"] == 1.0
    assert by_community["B"]["undirected_density"] == 1.0
    assert pairs == [{
        "source_community": "A",
        "target_community": "B",
        "edge_count": 1,
        "direction": "undirected",
    }]


def test_directed_community_density_keeps_both_directed_and_projection_counts():
    nodes = [1, 2, 3]
    labels = {1: "A", 2: "A", 3: "B"}
    directed = [(1, 2), (2, 1), (1, 3)]
    undirected = [(1, 2), (1, 3)]
    summary, rows, _pairs = module.community_connection_metrics(
        nodes,
        labels=labels,
        directed_edges=directed,
        undirected_edges=undirected,
        directed=True,
        top_communities=10,
    )
    assert summary["directed_internal_edges"] == 2
    assert summary["directed_cross_community_edges"] == 1
    assert summary["undirected_internal_edges"] == 1
    assert summary["undirected_cross_community_edges"] == 1
    community_a = next(row for row in rows if row["community_id"] == "A")
    assert community_a["directed_possible_edges"] == 2
    assert community_a["directed_density"] == 1.0
    assert community_a["undirected_density"] == 1.0


def test_disconnected_shortest_paths_report_reachability_and_finite_mean():
    graph = nx.Graph([(1, 2), (2, 3), (10, 11)])
    graph.add_node(20)
    summary, rows = module.shortest_path_samples(
        graph,
        source_ids=[1, 10],
    )
    by_source = {row["source_id"]: row for row in rows}
    assert by_source[1]["reachable_nodes"] == 3
    assert by_source[10]["reachable_nodes"] == 2
    assert math.isclose(by_source[1]["reachable_fraction"], 3 / 6)
    assert by_source[1]["mean_finite_distance"] == 1.5
    assert by_source[10]["mean_finite_distance"] == 1.0
    assert summary["finite_pairs"] == 3
    assert math.isclose(
        summary["mean_finite_distance"], 4 / 3, abs_tol=1e-6
    )
    assert summary["max_finite_distance"] == 2
    assert all(
        by_source[source]["unreachable_nodes"] > 0
        for source in (1, 10)
    )


def _write_parquet(path, columns):
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path / "part-00000.parquet")


def _write_summary(results_root, tag, dataset, graph_type, sample=False):
    results_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset,
        "tag": tag,
        "graph_type": graph_type,
        "sample_frac": 0.01 if sample else 1.0,
        "sample_mode": "edge" if sample else None,
    }
    (results_root / f"{tag}_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _write_facebook_input(tmp_path):
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    edges = [
        (1, 2), (2, 3), (3, 1),
        (3, 4), (4, 5), (5, 3),
        (5, 6),
    ]
    _write_parquet(
        parquet_root / "facebook" / "edges",
        {
            "src": [source for source, _target in edges],
            "dst": [target for _source, target in edges],
        },
    )
    _write_parquet(
        parquet_root / "facebook" / "vertices",
        {"id": [1, 2, 3, 4, 5, 6, 7]},
    )
    _write_summary(results_root, "facebook", "facebook", "undirected")
    return parquet_root, results_root


def test_run_dataset_writes_facebook_summary_csv_and_derived_metrics(tmp_path):
    parquet_root, results_root = _write_facebook_input(tmp_path)
    derived_root = parquet_root / "_derived"
    payload = module.run_dataset(
        "facebook",
        parquet_root=parquet_root,
        results_root=results_root,
        derived_root=derived_root,
        landmark_count=3,
        landmark_seed=7,
    )
    validate_result_envelope(payload)
    assert payload["module"] == "aggregation"
    assert payload["status"] == "success"
    assert payload["scope"]["graph_type"] == "undirected"
    metrics = payload["result"]["metrics"]
    assert metrics["triangles"]["value"]["measurement_mode"] == "exact_full"
    assert metrics["reciprocity"]["status"] == "not_applicable"
    for metric in metrics.values():
        assert metric["scope"]
        assert metric["formula"]
        assert metric["explanation"]
        assert metric["social_meaning"]
    assert payload["result"]["checks"]["all_passed"] is True
    for filename in (
        "facebook_community_density.csv",
        "facebook_cross_community_edges.csv",
        "facebook_path_samples.csv",
        "facebook_clustering_by_degree.csv",
    ):
        assert (results_root / "aggregation" / filename).is_file()
    derived = (
        derived_root
        / "facebook"
        / "ads"
        / "aggregation_node_metrics"
        / "part-00000.parquet"
    )
    assert derived.is_file()
    table = pq.read_table(derived)
    assert {"node_id", "local_clustering", "community_id"} <= set(
        table.column_names
    )


def _write_livejournal_e1_input(tmp_path):
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    directed = [
        (1, 2), (2, 1),
        (1, 3),
        (2, 4),
        (3, 4),
    ]
    _write_parquet(
        parquet_root / "livejournal_e1" / "edges",
        {
            "src": [source for source, _target in directed],
            "dst": [target for _source, target in directed],
        },
    )
    _write_parquet(
        parquet_root / "livejournal_e1" / "vertices",
        {"id": [1, 2, 3, 4, 5]},
    )
    _write_parquet(
        parquet_root
        / "livejournal_e1"
        / "ads"
        / "community_assignments"
        / "algorithm=lpa",
        {
            "node_id": [1, 2, 3, 4, 5],
            "group_id": ["lpa_1", "lpa_1", "lpa_2", "lpa_2", "lpa_3"],
        },
    )
    _write_summary(
        results_root,
        "livejournal_e1",
        "livejournal",
        "directed",
        sample=True,
    )
    return parquet_root, results_root


def test_run_dataset_livejournal_keeps_sample_and_directional_boundaries(tmp_path):
    parquet_root, results_root = _write_livejournal_e1_input(tmp_path)
    payload = module.run_dataset(
        "livejournal_e1",
        parquet_root=parquet_root,
        results_root=results_root,
        derived_root=parquet_root / "_derived",
        landmark_count=2,
        landmark_seed=7,
    )
    validate_result_envelope(payload)
    assert payload["scope"]["graph_scope"] == "sample"
    assert payload["scope"]["sample_frac"] == 0.01
    assert payload["scope"]["graph_type"] == (
        "directed_and_undirected_projection"
    )
    metrics = payload["result"]["metrics"]
    assert metrics["triangles"]["value"]["measurement_mode"] == (
        "exact_within_1pct_edge_sample_not_full_estimate"
    )
    assert metrics["reciprocity"]["value"]["reciprocal_pairs"] == 1
    assert metrics["reciprocity"]["value"]["rate"] == 0.4
    assert metrics["degree_assortativity"]["value"]["definition"].startswith(
        "总度数=入度+出度"
    )
    assert any(
        "不能外推为全图估计" in text for text in payload["limitations"]
    )
    node = pq.read_table(
        parquet_root
        / "_derived"
        / "livejournal_e1"
        / "ads"
        / "aggregation_node_metrics"
        / "part-00000.parquet"
    ).to_pylist()
    assert {"in_degree", "out_degree", "total_degree"} <= set(node[0])


def test_livejournal_missing_lpa_labels_fails_closed(tmp_path):
    parquet_root, results_root = _write_livejournal_e1_input(tmp_path)
    assignment_dir = (
        parquet_root
        / "livejournal_e1"
        / "ads"
        / "community_assignments"
        / "algorithm=lpa"
    )
    for path in assignment_dir.glob("*"):
        path.unlink()
    assignment_dir.rmdir()
    with pytest.raises(module.MissingCommunityLabels, match="缺少"):
        module.run_dataset(
            "livejournal_e1",
            parquet_root=parquet_root,
            results_root=results_root,
            derived_root=parquet_root / "_derived",
        )


def _run_page(dataset):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.aggregation import render\n"
        "render(%r)\n"
    ) % (str(ROOT), dataset)
    return AppTest.from_string(script, default_timeout=60).run()


def test_aggregation_page_renders_real_temp_outputs(tmp_path, monkeypatch):
    parquet_root, results_root = _write_facebook_input(tmp_path)
    module.run_dataset(
        "facebook",
        parquet_root=parquet_root,
        results_root=results_root,
        derived_root=parquet_root / "_derived",
        landmark_count=3,
        landmark_seed=7,
    )
    monkeypatch.setattr(page, "RESULTS_DIR", results_root)
    ui.set_formal_mode(True)
    at = _run_page("facebook")
    assert not at.exception
    metrics = {item.label: item.value for item in at.metric}
    assert {
        "输入节点", "无向投影边", "三角形数量", "平均局部聚类",
        "度数同配性", "有向互惠率", "跨社区比例", "地标平均可达比例",
    } <= set(metrics)
    assert metrics["有向互惠率"] == "不适用"
    assert "有向互惠率不适用" in " ".join(
        item.value for item in at.caption
    )
    assert len(at.get("plotly_chart")) >= 2
    assert any("社区密度" in item.label for item in at.expander)
    text = " ".join(item.value for item in at.caption)
    assert "不代表社区" in text or "不表示社区" in text


def test_aggregation_page_missing_result_is_strict_in_formal_and_debug(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(page, "RESULTS_DIR", tmp_path)
    ui.set_formal_mode(True)
    formal = _run_page("facebook")
    assert not formal.exception
    assert "暂无结果" not in [item.value for item in formal.info]
    ui.set_formal_mode(False)
    debug = _run_page("facebook")
    assert not debug.exception
    assert "暂无结果" in [item.value for item in debug.info]
    ui.set_formal_mode(True)


@pytest.mark.parametrize("dataset", ["facebook", "livejournal"])
def test_real_aggregation_pages_render_committed_results(dataset):
    ui.set_formal_mode(True)
    at = _run_page(dataset)
    assert not at.exception
    metrics = {item.label: item.value for item in at.metric}
    assert {"输入节点", "三角形数量", "平均局部聚类", "度数同配性"} <= set(
        metrics
    )
    assert len(at.get("plotly_chart")) >= 2
    captions = " ".join(item.value for item in at.caption)
    if dataset == "livejournal":
        assert "1% 边抽样" in captions
        assert "不是全图估计" in captions
    else:
        page_text = captions + " " + " ".join(
            item.value for item in at.markdown
        )
        assert "全量无向 Facebook" in page_text
