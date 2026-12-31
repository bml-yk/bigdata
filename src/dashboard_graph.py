# -*- coding: utf-8 -*-
"""Reusable loader and Plotly renderer for graph-view 1.0 assets."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import plotly.graph_objects as go

from src import dashboard_ui as ui


PALETTE = (
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ac",
    "#86bcb6",
    "#d37295",
)
OTHER_COLOR = "#94a3b8"
UNGROUPED_COLOR = "#64748b"


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def load_manifest(root: Path, dataset: str) -> dict | None:
    manifest = _read_json(Path(root) / dataset / "manifest.json")
    if manifest is None or manifest.get("dataset") != dataset:
        return None
    views = manifest.get("views")
    return manifest if isinstance(views, list) and views else None


def load_view(root: Path, dataset: str, entry: dict) -> dict | None:
    base = (Path(root) / dataset).resolve()
    relative = (entry or {}).get("path")
    if not isinstance(relative, str) or not relative or relative.startswith("/"):
        return None
    if "\\" in relative or ".." in Path(relative).parts:
        return None
    path = (base / relative).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        return None
    view = _read_json(path)
    if view is None or view.get("dataset") != dataset:
        return None
    return view


def choose_default(manifest: dict) -> dict | None:
    views = manifest.get("views") or []
    default_id = manifest.get("default_view")
    for entry in views:
        if entry.get("id") == default_id:
            return entry
    for entry in views:
        if entry.get("recommended"):
            return entry
    return views[0] if views else None


def grouping_label(grouping: dict) -> str:
    suffix = "可重叠" if grouping.get("kind") == "overlapping" else "互斥划分"
    return f"{grouping.get('name', grouping.get('id'))}（{suffix}）"


def _first_group(node: dict, grouping_id: str):
    value = (node.get("memberships") or {}).get(grouping_id)
    if isinstance(value, list):
        return sorted(str(item) for item in value)[0] if value else None
    return str(value) if value is not None else None


def _hover_text(node: dict, grouping_id: str | None) -> str:
    lines = [
        f"<b>{node.get('label', node.get('id', ''))}</b>",
        f"节点：{node.get('source_id', '')}",
        f"关系度数：{node.get('degree', 0)}",
    ]
    attributes = node.get("attributes") or {}
    for key, label in (
        ("in_degree", "入度"),
        ("out_degree", "出度"),
        ("core_number", "core number"),
        ("pagerank", "PageRank"),
    ):
        if attributes.get(key) is not None:
            lines.append(f"{label}：{attributes[key]}")
    if grouping_id:
        membership = (node.get("memberships") or {}).get(grouping_id)
        if isinstance(membership, list):
            lines.append("所属分组：" + "、".join(sorted(str(item) for item in membership)))
        elif membership is not None:
            lines.append(f"所属分组：{membership}")
    return "<br>".join(lines)


def build_network_figure(view: dict, grouping_id: str | None = None) -> go.Figure:
    nodes = view.get("nodes") or []
    edges = view.get("edges") or []
    positions = {
        node["id"]: (float(node["x"]), float(node["y"]))
        for node in nodes
    }
    fig = go.Figure()

    if edges:
        xs, ys = [], []
        for edge in edges:
            start = positions.get(edge.get("source"))
            end = positions.get(edge.get("target"))
            if start is None or end is None:
                continue
            xs.extend((start[0], end[0], None))
            ys.extend((start[1], end[1], None))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": "rgba(100,116,139,0.38)", "width": 0.8},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    groupings = {item.get("id"): item for item in view.get("groupings") or []}
    grouping = groupings.get(grouping_id)
    values = [_first_group(node, grouping_id) if grouping_id else None for node in nodes]
    counts = Counter(value for value in values if value is not None)
    allowed = [value for value, _ in counts.most_common(11)]
    allowed_set = set(allowed)
    color_map = {value: PALETTE[index % len(PALETTE)] for index, value in enumerate(allowed)}
    labels = {
        group.get("id"): group.get("label", group.get("id"))
        for group in (grouping or {}).get("groups") or []
    }

    categories = [
        value
        if value in allowed_set
        else ("其他分组" if value is not None else "未分组")
        for value in values
    ]
    display_order = list(allowed)
    for fallback in ("其他分组", "未分组"):
        if fallback in categories:
            display_order.append(fallback)

    for category in display_order:
        indexes = [index for index, item in enumerate(categories) if item == category]
        if not indexes:
            continue
        selected_nodes = [nodes[index] for index in indexes]
        degree_values = [max(1.0, float(node.get("degree") or 1)) for node in selected_nodes]
        sizes = [
            (
                19
                if node.get("is_focus")
                else max(
                    7,
                    min(
                        17,
                        5.5 + 2.2 * math.log1p(degree),
                    ),
                )
            )
            for node, degree in zip(selected_nodes, degree_values)
        ]
        colors = [
            color_map.get(
                category,
                OTHER_COLOR if category == "其他分组" else UNGROUPED_COLOR,
            )
        ] * len(indexes)
        name = labels.get(category, category)
        fig.add_trace(
            go.Scatter(
                x=[float(node["x"]) for node in selected_nodes],
                y=[float(node["y"]) for node in selected_nodes],
                mode="markers",
                name=name,
                text=[_hover_text(node, grouping_id) for node in selected_nodes],
                hoverinfo="text",
                marker={
                    "size": sizes,
                    "color": colors,
                    "line": {"width": 1.0, "color": "rgba(255,255,255,0.78)"},
                    "opacity": 0.94,
                },
            )
        )

    if view.get("directed") and edges:
        mid_x, mid_y, angles = [], [], []
        for edge in edges[:500]:
            start = positions.get(edge.get("source"))
            end = positions.get(edge.get("target"))
            if start is None or end is None:
                continue
            dx, dy = end[0] - start[0], end[1] - start[1]
            if abs(dx) < 1e-12 and abs(dy) < 1e-12:
                continue
            mid_x.append((start[0] + end[0]) / 2)
            mid_y.append((start[1] + end[1]) / 2)
            # Plotly's arrow marker starts pointing up; this gives the
            # clockwise rotation needed to align it with the plotted vector.
            angles.append(math.degrees(math.atan2(dx, dy)))
        if mid_x:
            fig.add_trace(
                go.Scatter(
                    x=mid_x,
                    y=mid_y,
                    mode="markers",
                    marker={
                        "symbol": "arrow",
                        "angle": angles,
                        "size": 8,
                        "color": "rgba(37,99,235,0.76)",
                    },
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    fig.update_layout(
        height=560,
        margin={"l": 8, "r": 8, "t": 14, "b": 10},
        paper_bgcolor=ui.THEME["card"],
        plot_bgcolor=ui.THEME["card"],
        font={"color": ui.THEME["body"], "size": 12},
        hoverlabel={
            "font_size": 12,
            "bgcolor": "#FFFFFF",
            "bordercolor": ui.THEME["border"],
            "font_color": ui.THEME["text"],
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.04,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 11},
        },
        xaxis={"visible": False, "scaleanchor": "y"},
        yaxis={"visible": False},
    )
    return fig
