# -*- coding: utf-8 -*-
"""AppTest coverage for the reusable node-profile panel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src import dashboard_ui as ui  # noqa: E402
from src import node_profile  # noqa: E402
from src.dashboard_pages import _node_profile_panel as panel  # noqa: E402
from src.dashboard_pages import PAGE_SPECS  # noqa: E402


def _view():
    nodes = [
        {
            "id": "facebook:698:1",
            "source_id": "1",
            "label": "节点1",
            "kind": "person",
            "degree": 2,
            "is_focus": True,
            "memberships": {
                "circle": ["circleA", "circleB"],
                "louvain_ego": "A",
            },
            "attributes": {"pagerank": 0.4, "core_number": 2},
            "x": 0.0,
            "y": 0.0,
        },
        {
            "id": "facebook:698:2",
            "source_id": "2",
            "label": "节点2",
            "kind": "person",
            "degree": 2,
            "is_focus": False,
            "memberships": {
                "circle": ["circleA"],
                "louvain_ego": "B",
            },
            "attributes": {"pagerank": 0.3, "core_number": 1},
            "x": 1.0,
            "y": 0.0,
        },
        {
            "id": "facebook:698:3",
            "source_id": "3",
            "label": "节点3",
            "kind": "person",
            "degree": 1,
            "is_focus": False,
            "memberships": {"circle": ["circleB"]},
            "attributes": {"pagerank": 0.3},
            "x": 2.0,
            "y": 0.0,
        },
    ]
    return {
        "schema_version": "1.0",
        "dataset": "facebook",
        "view_id": "facebook_ego_698",
        "view_kind": "node_network",
        "directed": False,
        "scope": {
            "tag": "facebook",
            "scope": "full",
            "visual_sample": False,
            "selection": "测试",
            "sample_frac": 1.0,
            "ego": 698,
        },
        "layout": {
            "engine": "test",
            "seed": 1,
            "iterations": 1,
            "coordinates": "normalized",
        },
        "groupings": [],
        "nodes": nodes,
        "edges": [
            {
                "source": "facebook:698:1",
                "target": "facebook:698:2",
                "weight": 1,
            },
            {
                "source": "facebook:698:1",
                "target": "facebook:698:3",
                "weight": 1,
            },
            {
                "source": "facebook:698:2",
                "target": "facebook:698:3",
                "weight": 1,
            },
        ],
        "view_summary": {"nodes": 3, "edges": 3},
    }


def _overlay(view):
    return {
        "schema_version": "1.0",
        "module": "node_profile_overlay",
        "dataset": "facebook",
        "tag": "facebook",
        "view_id": view["view_id"],
        "view_nodes_sha256": node_profile.view_nodes_sha256(view),
        "view_scope": view["scope"],
        "provenance": {
            "script": "src/build_node_profile_overlays.py",
            "inputs": ["data/parquet/facebook/ads/core_assignments"],
        },
        "nodes": {
            "1": {
                "memberships": {
                    "louvain_ego": {
                        "value": "A",
                        "algorithm": "louvain_ego",
                        "tag": "facebook",
                        "ego": 698,
                    }
                }
            }
        },
    }


def _run(view, overlay=None):
    script = (
        "import json, sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages._node_profile_panel import render_node_profile_panel\n"
        "view = json.loads(%r)\n"
        "overlay = %s\n"
        "render_node_profile_panel('facebook', view, 'facebook:698:1', overlay=overlay)\n"
    ) % (
        str(ROOT),
        json.dumps(view, ensure_ascii=False),
        "json.loads(%r)" % json.dumps(overlay, ensure_ascii=False)
        if overlay is not None
        else "None",
    )
    return AppTest.from_string(script, default_timeout=60).run()


def _rendered_text(at):
    parts = []
    for collection in (
        at.markdown,
        at.caption,
        at.info,
        at.warning,
        at.dataframe,
    ):
        parts.extend(str(item.value) for item in collection)
    return "\n".join(parts)


def _view_without_cross_module_fields():
    view = _view()
    for node in view["nodes"]:
        node["attributes"].pop("core_number", None)
        node["memberships"] = {}
    return view


def test_missing_overlay_formal_mode_keeps_base_profile_and_hides_warning(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(panel, "RESULTS_DIR", tmp_path)
    ui.set_formal_mode(True)
    at = _run(_view())
    assert not at.exception
    assert any("节点档案与跨模块对比" in item.label for item in at.expander)
    assert len(at.dataframe) >= 1
    assert not any("跨模块补充字段不可用" in item.value for item in at.info)


def test_missing_overlay_debug_mode_shows_expected_source(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "RESULTS_DIR", tmp_path)
    ui.set_formal_mode(False)
    at = _run(_view())
    assert not at.exception
    assert any("跨模块补充字段不可用" in item.value for item in at.info)
    captions = " ".join(item.value for item in at.caption)
    assert "results/node_profiles/facebook/facebook_ego_698.json" in captions
    ui.set_formal_mode(True)


def test_corrupt_overlay_is_reported_without_breaking_page(tmp_path, monkeypatch):
    target = tmp_path / "node_profiles" / "facebook"
    target.mkdir(parents=True)
    (target / "facebook_ego_698.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(panel, "RESULTS_DIR", tmp_path)
    ui.set_formal_mode(False)
    at = _run(_view())
    assert not at.exception
    assert any("补全文件损坏" in item.value for item in at.info)
    ui.set_formal_mode(True)


def test_valid_overlay_renders_profile_and_same_view_comparison():
    view = _view()
    ui.set_formal_mode(True)
    at = _run(view, _overlay(view))
    assert not at.exception
    assert len(at.selectbox) == 1
    assert at.selectbox[0].label == "选择同一视图中的第二节点"
    assert "facebook_ego_698" in at.selectbox[0].key
    assert "1" in at.selectbox[0].key
    assert len(at.dataframe) >= 3
    captions = " ".join(item.value for item in at.caption)
    assert "共同邻居" not in captions
    assert "互斥社区" in captions
    rendered = _rendered_text(at)
    assert "不可比较" not in rendered
    assert "领结区域" not in rendered


def test_formal_mode_hides_missing_cross_module_fields_in_comparison(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(panel, "RESULTS_DIR", tmp_path)
    ui.set_formal_mode(True)
    at = _run(_view_without_cross_module_fields())
    assert not at.exception
    rendered = _rendered_text(at)
    assert "暂无结果" not in rendered
    assert "不可比较" not in rendered
    assert "k-core（无向投影）" not in rendered
    assert "领结区域" not in rendered
    captions = " ".join(item.value for item in at.caption)
    assert "共同邻居" in " ".join(item.value for item in at.markdown)


def test_debug_mode_keeps_missing_comparison_reasons(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "RESULTS_DIR", tmp_path)
    ui.set_formal_mode(False)
    at = _run(_view_without_cross_module_fields())
    assert not at.exception
    rendered = _rendered_text(at)
    assert "不可比较" in rendered
    assert "k-core（无向投影）" in rendered
    assert "领结区域" in rendered
    captions = " ".join(item.value for item in at.caption)
    assert "互斥社区：不可比较" in captions
    assert "领结区域：不可比较" in captions
    ui.set_formal_mode(True)


def test_loader_rejects_path_traversal_without_touching_files(tmp_path):
    view = _view()
    view["view_id"] = "../escape"
    overlay = panel.load_node_profile_overlay(tmp_path, "facebook", view)
    assert overlay["_load_error"] == "图视图 tag 或 view_id 含非法路径字符"


def test_node_profile_does_not_add_a_parallel_page():
    ids = {spec.id for spec in PAGE_SPECS}
    assert "node_profile" not in ids
    assert "influence" in ids


@pytest.mark.parametrize("dataset", ["facebook", "livejournal"])
def test_profile_panel_is_embedded_in_real_influence_page(dataset):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.influence import render\n"
        "render(%r)\n"
    ) % (str(ROOT), dataset)
    ui.set_formal_mode(True)
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    assert any("节点档案与跨模块对比" in item.label for item in at.expander)
    rendered = _rendered_text(at)
    assert "不可比较" not in rendered
