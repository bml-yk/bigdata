# -*- coding: utf-8 -*-
"""C 的节点与影响力页面、节点选择和缺失数据处理测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import dashboard_ui as ui  # noqa: E402
from src.dashboard_pages import influence as page  # noqa: E402


def _node(node_id, degree, score, *, source_id=None, focus=False, core=None, directed=False):
    attrs = {"pagerank": score}
    if core is not None:
        attrs["core_number"] = core
    if directed:
        attrs.update({"in_degree": degree - 1, "out_degree": 1})
    return {
        "id": "livejournal:%s" % node_id if directed else "facebook:698:%s" % node_id,
        "source_id": str(node_id if source_id is None else source_id),
        "label": str(node_id),
        "kind": "person",
        "degree": degree,
        "is_focus": focus,
        "memberships": {},
        "attributes": attrs,
        "x": float(node_id) * 0.1,
        "y": float(node_id) * 0.05,
    }


def _view(directed=False):
    nodes = [
        _node(1, 3, 0.15, focus=True, core=2, directed=directed),
        _node(2, 1, 0.45, core=1, directed=directed),
        _node(3, 2, 0.25, core=2, directed=directed),
        _node(9, 1, 0.15, core=1, directed=directed),
    ]
    if directed:
        edges = [
            {"source": "livejournal:1", "target": "livejournal:2", "weight": 1},
            {"source": "livejournal:2", "target": "livejournal:3", "weight": 1},
            {"source": "livejournal:3", "target": "livejournal:1", "weight": 1},
            {"source": "livejournal:1", "target": "livejournal:3", "weight": 1},
        ]
    else:
        edges = [
            {"source": "facebook:698:1", "target": "facebook:698:2", "weight": 1},
            {"source": "facebook:698:1", "target": "facebook:698:3", "weight": 1},
            {"source": "facebook:698:2", "target": "facebook:698:3", "weight": 1},
            {"source": "facebook:698:1", "target": "facebook:698:9", "weight": 1},
        ]
    return {
        "schema_version": "1.0",
        "dataset": "livejournal" if directed else "facebook",
        "view_id": "test_view",
        "view_kind": "node_network",
        "directed": directed,
        "scope": {"tag": "test", "scope": "full", "visual_sample": False, "selection": "测试"},
        "layout": {"engine": "test", "seed": 1, "iterations": 1, "coordinates": "normalized"},
        "groupings": [],
        "nodes": nodes,
        "edges": edges,
        "view_summary": {"nodes": len(nodes), "edges": len(edges)},
    }


def test_ranked_nodes_supports_different_metrics_and_stable_ties():
    view = _view()
    pr_order = [node["label"] for node in page.ranked_nodes(view, "pagerank")]
    degree_order = [node["label"] for node in page.ranked_nodes(view, "degree")]
    assert pr_order == ["2", "3", "1", "9"]  # score tie broken by source_id
    assert degree_order == ["1", "3", "2", "9"]
    assert pr_order != degree_order
    ranks = page._rank_map(view)
    assert ranks["pagerank"]["facebook:698:2"] == 1
    assert ranks["degree"]["facebook:698:1"] == 1


def test_neighborhood_view_is_one_hop_and_does_not_mutate_a_view():
    view = _view(directed=True)
    neighbors = page._neighbor_ids(view, "livejournal:2")
    assert neighbors == {"livejournal:1", "livejournal:3"}
    sub = page.build_neighborhood_view(view, "livejournal:2")
    assert {node["id"] for node in sub["nodes"]} == {"livejournal:1", "livejournal:2", "livejournal:3"}
    assert "livejournal:9" not in {node["id"] for node in sub["nodes"]}
    assert sub["directed"] is True
    assert sub["groupings"] == []
    assert next(node for node in sub["nodes"] if node["id"] == "livejournal:2")["is_focus"] is True
    assert all(edge["source"].startswith("livejournal:") for edge in sub["edges"])
    assert len(view["nodes"]) == 4
    assert view["nodes"][0]["is_focus"] is True  # 原对象仅原有焦点保持为真


def test_comparison_figure_and_rows_expose_degree_and_pagerank():
    view = _view()
    fig = page.build_comparison_figure(view, "facebook:698:2")
    assert len(fig.data) == 2
    assert list(fig.data[0].x) == [1.0, 2.0, 3.0, 1.0]
    assert list(fig.data[0].y) == pytest.approx([0.45, 0.25, 0.15, 0.15])
    assert fig.data[1].x[0] == 1.0 and fig.data[1].y[0] == 0.45
    frame = page.comparison_rows(view, limit=2)
    assert list(frame.columns[:4]) == ["排名", "节点", "无向度", "PageRank"]
    assert list(frame["节点"]) == ["2", "3"]
    assert "无向度" in frame.columns and "入度" not in frame.columns
    directed_frame = page.comparison_rows(_view(directed=True), limit=1)
    assert "入度" in directed_frame.columns and "出度" in directed_frame.columns


def _run_real(dataset):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.influence import render\n"
        "render(%r)\n"
    ) % (str(ROOT), dataset)
    ui.set_formal_mode(True)
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize("dataset", ["facebook", "livejournal"])
def test_influence_page_renders_real_pagerank_and_a_graph_views(dataset):
    at = _run_real(dataset)
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    labels = set(metrics)
    assert {"计算节点数", "计算边数", "最高 PageRank", "最高节点"} <= labels
    assert "节点与影响力" in {item.value for item in at.subheader}
    assert len(at.selectbox) >= 2
    assert len(at.get("plotly_chart")) >= 2
    captions = " ".join(item.value for item in at.caption)
    markdown = " ".join(item.value for item in at.markdown)
    assert "度数与 PageRank" in markdown
    assert "SELECTED NODE" in markdown
    if dataset == "facebook":
        assert "全量无向 Facebook" in captions
        assert "无向度" in markdown
    else:
        assert "livejournal_e1 的 1% 边抽样有向图" in captions
        assert "完整计算范围" in captions
        assert metrics["计算节点数"] == "853,397"
        assert metrics["计算边数"] == "684,659"
        assert metrics["最高节点"] == "96,832"
        assert "出度" in markdown and "入度" in markdown


def _valid_summary(dataset):
    return {
        "dataset": dataset,
        "tag": "facebook",
        "graph_type": "undirected",
        "scope": "full",
        "scope_label": "测试 PageRank 范围",
        "algorithm": "power_iteration_pagerank",
        "implementation": "test",
        "damping_factor": 0.85,
        "reset_probability": 0.15,
        "max_iterations": 100,
        "iterations": 10,
        "convergence_threshold": 1e-10,
        "converged": True,
        "dangling_nodes": 0,
        "dangling_node_policy": "均匀分摊",
        "score_normalization": "sum_to_one",
        "nodes": 4,
        "edges": 4,
        "score_sum": 1.0,
        "score_min": 0.15,
        "score_max": 0.45,
        "top_node": {"node_id": 2, "score": 0.45},
    }


def _write_fake_graph(base: Path, include_pagerank: bool, dataset="facebook"):
    ds_dir = base / dataset
    ds_dir.mkdir(parents=True)
    view = _view()
    if not include_pagerank:
        for node in view["nodes"]:
            node["attributes"].pop("pagerank", None)
    (ds_dir / "view.json").write_text(json.dumps(view, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "dataset": dataset,
        "graph_type": "undirected",
        "default_view": view["view_id"],
        "views": [{
            "id": view["view_id"], "title": "测试视图", "path": "view.json",
            "view_kind": "node_network", "nodes": 4, "edges": 4,
            "recommended": True, "scope": view["scope"],
        }],
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _run_temp(dataset):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages import influence\n"
        "influence.render(%r)\n"
    ) % (str(ROOT), dataset)
    return AppTest.from_string(script, default_timeout=60).run()


def test_missing_or_malformed_summary_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(page, "GRAPH_VIEWS_DIR", tmp_path / "results" / "graph_views")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "facebook_pagerank_summary.json").write_text("{broken", encoding="utf-8")
    assert page.load_summary("facebook") is None

    ui.set_formal_mode(False)
    at = _run_temp("facebook")
    assert not at.exception
    assert "暂无结果" in [item.value for item in at.info]
    ui.set_formal_mode(True)
    at_formal = _run_temp("facebook")
    assert not at_formal.exception
    assert "暂无结果" not in [item.value for item in at_formal.info]


def test_summary_without_pagerank_attributes_does_not_use_degree_as_substitute(tmp_path, monkeypatch):
    results = tmp_path / "results"
    graph_views = results / "graph_views"
    results.mkdir()
    _write_fake_graph(graph_views, include_pagerank=False)
    (results / "facebook_pagerank_summary.json").write_text(
        json.dumps(_valid_summary("facebook"), ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr(page, "RESULTS_DIR", results)
    monkeypatch.setattr(page, "GRAPH_VIEWS_DIR", graph_views)

    ui.set_formal_mode(False)
    at = _run_temp("facebook")
    assert not at.exception
    assert "暂无结果" in [item.value for item in at.info]
    assert not at.get("plotly_chart")
    assert any("pagerank" in item.value for item in at.caption)
    ui.set_formal_mode(True)


def test_valid_temp_summary_and_view_render_without_real_data(tmp_path, monkeypatch):
    results = tmp_path / "results"
    graph_views = results / "graph_views"
    results.mkdir()
    _write_fake_graph(graph_views, include_pagerank=True)
    (results / "facebook_pagerank_summary.json").write_text(
        json.dumps(_valid_summary("facebook"), ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr(page, "RESULTS_DIR", results)
    monkeypatch.setattr(page, "GRAPH_VIEWS_DIR", graph_views)
    ui.set_formal_mode(True)
    at = _run_temp("facebook")
    assert not at.exception
    assert "暂无结果" not in [item.value for item in at.metric]
    assert len(at.get("plotly_chart")) == 2
