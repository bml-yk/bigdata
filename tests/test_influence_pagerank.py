# -*- coding: utf-8 -*-
"""C 的 PageRank 算法、Parquet 契约与范围降级测试。"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "pagerank_influence", ROOT / "src" / "08_pagerank_influence.py"
)
pagerank = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pagerank
spec.loader.exec_module(pagerank)


def test_undirected_pagerank_symmetrizes_edges_and_removes_loops():
    scores, stats = pagerank.pagerank_power_iteration(
        (0, 1, 2),
        ((0, 1), (1, 0), (1, 2), (2, 0), (0, 0)),
        directed=False,
        damping=0.85,
        max_iter=200,
        tolerance=1e-12,
    )
    values = [score for _, score in scores]
    assert [node for node, _ in scores] == [0, 1, 2]
    assert all(math.isclose(value, 1.0 / 3.0, abs_tol=1e-10) for value in values)
    assert math.isclose(sum(values), 1.0, abs_tol=1e-12)
    assert stats["graph_edges"] == 3
    assert stats["self_loops_removed"] == 1
    assert stats["duplicate_or_reverse_edges_removed"] == 1
    assert stats["dangling_nodes"] == 0


def test_dangling_mass_is_redistributed_uniformly():
    scores, stats = pagerank.pagerank_power_iteration(
        (0, 1), ((0, 1),), directed=True, max_iter=500, tolerance=1e-13
    )
    by_node = dict(scores)
    assert stats["dangling_nodes"] == 1
    assert math.isclose(by_node[0], 0.3508771929824562, abs_tol=1e-10)
    assert math.isclose(by_node[1], 0.6491228070175437, abs_tol=1e-10)
    assert math.isclose(sum(by_node.values()), 1.0, abs_tol=1e-12)


def test_directed_pagerank_is_deterministic_and_not_degree_only():
    nodes = (0, 1, 2, 3)
    edges = ((0, 1), (2, 1), (3, 1))
    first, stats = pagerank.pagerank_power_iteration(nodes, edges, directed=True)
    second, _ = pagerank.pagerank_power_iteration(nodes, edges, directed=True)
    assert first == second
    assert stats["converged"] is True
    by_node = dict(first)
    assert max(by_node, key=by_node.get) == 1
    assert max(by_node.values()) > by_node[0]
    assert math.isclose(sum(by_node.values()), 1.0, abs_tol=1e-12)


def _write_small_facebook(root: Path):
    edges = root / "data" / "parquet" / "facebook" / "edges"
    vertices = root / "data" / "parquet" / "facebook" / "vertices"
    edges.mkdir(parents=True)
    vertices.mkdir(parents=True)
    pq.write_table(
        pa.table({"src": pa.array([0, 1, 2], type=pa.int64()), "dst": pa.array([1, 2, 0], type=pa.int64())}),
        str(edges / "part-00000.parquet"),
    )
    pq.write_table(
        pa.table({"id": pa.array([0, 1, 2], type=pa.int64())}),
        str(vertices / "part-00000.parquet"),
    )


def test_run_dataset_writes_contract_assets(tmp_path, monkeypatch):
    _write_small_facebook(tmp_path)
    monkeypatch.setattr(pagerank, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pagerank, "PARQUET_ROOT", tmp_path / "data" / "parquet")
    monkeypatch.setattr(pagerank, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(pagerank, "GRAPH_VIEWS_ROOT", tmp_path / "results" / "graph_views")

    summary = pagerank.run_dataset("facebook", max_iter=300, tolerance=1e-13, topk=3)

    assert summary["scope"] == "full"
    assert summary["graph_type"] == "undirected"
    assert summary["nodes"] == 3 and summary["edges"] == 3
    assert summary["converged"] is True
    assert summary["score_normalization"] == "sum_to_one"
    assert math.isclose(summary["score_sum"], 1.0, abs_tol=1e-12)
    assert summary["scores_path"] == "data/parquet/facebook/ads/pagerank_scores"

    table = pq.read_table(tmp_path / summary["scores_path"] / "part-00000.parquet")
    assert table.column_names == ["node_id", "score"]
    assert table.schema.field("node_id").type == pa.int64()
    assert table.schema.field("score").type == pa.float64()
    assert not table.schema.field("node_id").nullable
    assert not table.schema.field("score").nullable
    assert table.num_rows == 3
    assert math.isclose(sum(table.column("score").to_pylist()), 1.0, abs_tol=1e-12)

    top_path = tmp_path / summary["top_csv"]
    with open(top_path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["dataset", "rank", "node_id", "score"]
    assert len(rows) == 3
    assert [int(row["rank"]) for row in rows] == [1, 2, 3]
    assert {int(row["node_id"]) for row in rows} == {0, 1, 2}
    assert (tmp_path / "results" / "facebook_pagerank_summary.json").is_file()


def test_committed_summaries_are_formal_and_converged():
    facebook = json.loads(
        (ROOT / "results" / "facebook_pagerank_summary.json").read_text(encoding="utf-8")
    )
    livejournal = json.loads(
        (ROOT / "results" / "livejournal_e1_pagerank_summary.json").read_text(encoding="utf-8")
    )

    assert facebook["input_kind"] == "dwd_parquet"
    assert facebook["visual_sample"] is False
    assert facebook["nodes"] == 4039 and facebook["edges"] == 88234
    assert facebook["converged"] is True

    assert livejournal["input_kind"] == "dwd_parquet"
    assert livejournal["visual_sample"] is False
    assert livejournal["scope"] == "sample"
    assert livejournal["sample_frac"] == 0.01
    assert livejournal["graph_type"] == "directed"
    assert livejournal["nodes"] == 853397
    assert livejournal["input_edge_rows"] == 689865
    assert livejournal["edges"] == 684659
    assert livejournal["iterations"] == 107
    assert livejournal["max_iterations"] >= 120
    assert livejournal["converged"] is True
    assert livejournal["top_node"]["node_id"] == 96832


def _write_tiny_public_lj_view(root: Path):
    ds_dir = root / "results" / "graph_views" / "livejournal"
    (ds_dir / "local").mkdir(parents=True)
    view = {
        "schema_version": "1.0",
        "dataset": "livejournal",
        "view_id": "livejournal_hub_neighborhood",
        "view_kind": "node_network",
        "directed": True,
        "scope": {
            "tag": "livejournal_e1",
            "scope": "sample",
            "visual_sample": True,
            "selection": "测试局部视图",
            "sample_frac": 0.01,
            "sample_mode": "edge",
        },
        "layout": {"engine": "test", "seed": 1, "iterations": 1, "coordinates": "normalized"},
        "groupings": [],
        "nodes": [
            {
                "id": "livejournal:1", "source_id": "1", "label": "1",
                "kind": "person", "degree": 1, "is_focus": True,
                "memberships": {}, "attributes": {}, "x": 0.0, "y": 0.0,
            },
            {
                "id": "livejournal:2", "source_id": "2", "label": "2",
                "kind": "person", "degree": 1, "is_focus": False,
                "memberships": {}, "attributes": {}, "x": 1.0, "y": 0.0,
            },
        ],
        "edges": [{"source": "livejournal:1", "target": "livejournal:2", "weight": 1, "relation": "follow"}],
        "view_summary": {"nodes": 2, "edges": 1},
    }
    (ds_dir / "local" / "hub.json").write_text(json.dumps(view, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "dataset": "livejournal",
        "graph_type": "directed",
        "default_view": "livejournal_hub_neighborhood",
        "views": [{
            "id": "livejournal_hub_neighborhood", "title": "测试局部视图", "path": "local/hub.json",
            "view_kind": "node_network", "nodes": 2, "edges": 1,
            "recommended": True, "scope": view["scope"],
        }],
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return view


def test_livejournal_fallback_is_explicitly_scoped_to_public_view(tmp_path, monkeypatch):
    view = _write_tiny_public_lj_view(tmp_path)
    monkeypatch.setattr(pagerank, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pagerank, "PARQUET_ROOT", tmp_path / "data" / "parquet")
    monkeypatch.setattr(pagerank, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(pagerank, "GRAPH_VIEWS_ROOT", tmp_path / "results" / "graph_views")

    summary = pagerank.run_dataset("livejournal", livejournal_source="auto", max_iter=300, tolerance=1e-13)

    assert summary["dataset"] == "livejournal"
    assert summary["tag"] == "livejournal_e1"
    assert summary["input_kind"] == "a_public_local_view"
    assert summary["input_view_id"] == view["view_id"]
    assert summary["visual_sample"] is True
    assert summary["nodes"] == 2 and summary["edges"] == 1
    assert "仅代表当前视图内排序" in summary["scope_label"]
    assert "不代表 1% 全样本或全图" in summary["scope_label"]
    stored_view = json.loads(
        (tmp_path / "results" / "graph_views" / "livejournal" / "local" / "hub.json").read_text(encoding="utf-8")
    )
    assert stored_view == view  # C 的脚本不直接写 A 的图视图


def test_external_data_root_keeps_summary_paths_machine_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(pagerank, "PARQUET_ROOT", pagerank.PARQUET_ROOT)
    external_root = tmp_path / "external"
    parquet_root = external_root / "data" / "parquet"
    edge_dir = parquet_root / "livejournal_e1" / "edges"
    edge_dir.mkdir(parents=True)

    assert pagerank.configure_data_root(external_root) == parquet_root.resolve()
    assert pagerank._logical_path(edge_dir) == "data/parquet/livejournal_e1/edges"
    assert pagerank.DEFAULT_MAX_ITER >= 120


@pytest.mark.parametrize("damping", [0.0, 1.0, -0.2])
def test_invalid_damping_is_rejected(damping):
    with pytest.raises(ValueError):
        pagerank.pagerank_power_iteration((0,), (), directed=True, damping=damping)
