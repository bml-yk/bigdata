# -*- coding: utf-8 -*-
"""A graph-view builder and contract validation tests."""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from src import build_graph_views as builder
from src import validate_graph_views as validator


def _write_facebook_fixture(base: Path, ego: int = 698):
    base.mkdir(parents=True, exist_ok=True)
    (base / f"{ego}.edges").write_text(
        "\n".join(
            [
                f"{ego} 1",
                f"{ego} 2",
                "1 2",
                "2 3",
                "3 4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (base / f"{ego}.circles").write_text(
        "\n".join(
            [
                "circle0 1 2",
                "circle1 2 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_select_connected_view_is_complete_when_within_limits():
    graph = nx.path_graph([10, 20, 30, 40])
    selected, visual_sample = builder._select_connected_view(
        graph, 20, max_nodes=10, max_edges=10
    )
    assert visual_sample is False
    assert set(selected) == {10, 20, 30, 40}


def test_select_connected_view_stays_connected_and_bounded():
    graph = nx.Graph()
    graph.add_edges_from((0, node) for node in range(1, 20))
    selected, visual_sample = builder._select_connected_view(
        graph, 0, max_nodes=6, max_edges=5
    )
    assert visual_sample is True
    assert len(selected) == 6
    assert selected.number_of_edges() == 5
    assert nx.is_connected(selected)
    assert 0 in selected


def test_facebook_ego_view_preserves_overlapping_circles(tmp_path, monkeypatch):
    _write_facebook_fixture(tmp_path)
    monkeypatch.setattr(builder, "FACEBOOK_DIR", tmp_path)
    view = builder.build_facebook_ego_view(
        698,
        max_nodes=220,
        max_edges=1500,
        seed=42,
        iterations=8,
    )
    assert view["view_id"] == "facebook_ego_698"
    assert view["scope"]["visual_sample"] is False
    assert view["view_summary"] == {"nodes": 5, "edges": 5}
    overlap = [
        node
        for node in view["nodes"]
        if len((node.get("memberships") or {}).get("circle") or []) > 1
    ]
    assert overlap
    assert all(node["id"].startswith("facebook:698:") for node in view["nodes"])
    assert all(node["is_focus"] for node in view["nodes"] if node["source_id"] == "698")


def test_builder_writes_contract_valid_manifest_and_views(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_facebook_fixture(raw)
    monkeypatch.setattr(builder, "FACEBOOK_DIR", raw)
    monkeypatch.setattr(builder, "FACEBOOK_EGOS", (698,))
    monkeypatch.setattr(builder, "DEFAULT_EGO", 698)
    output = tmp_path / "graph_views"
    summary = builder.build_dataset(
        "facebook",
        output,
        max_nodes=220,
        max_edges=1500,
        seed=42,
        iterations=8,
    )
    assert summary["views"][0] == "facebook_ego_698"
    assert validator.validate_tree(output, validator.SCHEMA_DIR) == []
    manifest = json.loads(
        (output / "facebook" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["default_view"] == "facebook_ego_698"
    assert len(manifest["views"]) == 1


def test_validator_rejects_dangling_edge_and_path_escape(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_facebook_fixture(raw)
    monkeypatch.setattr(builder, "FACEBOOK_DIR", raw)
    monkeypatch.setattr(builder, "FACEBOOK_EGOS", (698,))
    monkeypatch.setattr(builder, "DEFAULT_EGO", 698)
    output = tmp_path / "graph_views"
    builder.build_dataset(
        "facebook",
        output,
        max_nodes=220,
        max_edges=1500,
        seed=42,
        iterations=4,
    )
    view_path = output / "facebook" / "egos" / "698.json"
    view = json.loads(view_path.read_text(encoding="utf-8"))
    view["edges"][0]["target"] = "facebook:698:missing"
    view_path.write_text(json.dumps(view, ensure_ascii=False), encoding="utf-8")
    errors = validator.validate_tree(output, validator.SCHEMA_DIR)
    assert any("不存在的节点" in error for error in errors)

    manifest_path = output / "facebook" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["views"][0]["path"] = "../escape.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errors = validator.validate_tree(output, validator.SCHEMA_DIR)
    assert any(
        "does not match" in error or "越出" in error
        for error in errors
    )
