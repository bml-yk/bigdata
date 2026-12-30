# -*- coding: utf-8 -*-
"""Reusable graph renderer tests."""
from __future__ import annotations

from src import dashboard_graph as graph


def _view(directed=False, circles=None):
    circles = circles or {"circle0": ["n0", "n1"], "circle1": ["n1"]}
    nodes = []
    for index in range(3):
        node_id = f"n{index}"
        memberships = {
            "circle": [
                group_id
                for group_id, members in circles.items()
                if node_id in members
            ]
        }
        if not memberships["circle"]:
            memberships = {}
        elif len(memberships["circle"]) == 1:
            memberships["circle"] = memberships["circle"][0]
        nodes.append(
            {
                "id": f"n{index}",
                "source_id": str(index),
                "label": f"节点 {index}",
                "kind": "person",
                "degree": index + 1,
                "is_focus": index == 0,
                "memberships": memberships,
                "attributes": {"in_degree": index, "out_degree": 1},
                "x": index / 3,
                "y": -index / 3,
            }
        )
    return {
        "schema_version": "1.0",
        "dataset": "facebook",
        "view_id": "test",
        "view_kind": "node_network",
        "directed": directed,
        "scope": {
            "tag": "facebook",
            "scope": "full",
            "visual_sample": False,
            "selection": "测试",
        },
        "layout": {
            "engine": "test",
            "seed": 1,
            "iterations": 1,
            "coordinates": "normalized",
        },
        "groupings": [
            {
                "id": "circle",
                "name": "人工圈子",
                "kind": "overlapping",
                "groups": [
                    {"id": "circle0", "label": "circle0", "size": 2},
                    {"id": "circle1", "label": "circle1", "size": 2},
                ],
            }
        ],
        "nodes": nodes,
        "edges": [
            {"source": "n0", "target": "n1", "weight": 1},
            {"source": "n1", "target": "n2", "weight": 1},
        ],
        "view_summary": {"nodes": 3, "edges": 2},
    }


def test_network_figure_keeps_all_overlapping_memberships_in_hover():
    fig = graph.build_network_figure(_view(), grouping_id="circle")
    assert fig.data[0].mode == "lines"
    hover = " ".join(text for trace in fig.data[1:] for text in trace.text)
    assert "circle0" in hover and "circle1" in hover
    assert fig.layout.xaxis.visible is False


def test_directed_network_adds_arrow_trace():
    fig = graph.build_network_figure(_view(directed=True), grouping_id="circle")
    arrow_traces = [trace for trace in fig.data if trace.marker.symbol == "arrow"]
    assert len(arrow_traces) == 1
    assert len(arrow_traces[0].x) == 2


def test_view_path_cannot_escape_dataset_directory(tmp_path):
    dataset = tmp_path / "facebook"
    dataset.mkdir()
    (tmp_path / "outside.json").write_text(
        '{"dataset":"facebook"}', encoding="utf-8"
    )
    assert graph.load_view(
        tmp_path, "facebook", {"path": "../outside.json"}
    ) is None
