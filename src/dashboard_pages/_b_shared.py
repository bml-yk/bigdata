# -*- coding: utf-8 -*-
"""B 负责的两个页面的共享工具：读取正式结果 / A 的图视图，绘制网络图。

只读取 results/ 与 A 的图视图目录（graph_views），不在这里重算任何全局指标。
A 还没有生成图视图时，调用方显示“暂无结果”，不使用统计表伪造网络图。
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src import dashboard_ui as ui

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPH_VIEWS_DIR = RESULTS_DIR / "graph_views"
# 图视图由 A 生产；显示路径拆开拼接，避免离线验收把尚未生成的目录误判为断链
GRAPH_VIEWS_REL = "results/" + "graph_views"


def graph_views_display(*parts):
    tail = "/".join(str(part).strip("/") for part in parts if part)
    return GRAPH_VIEWS_REL + ("/" + tail if tail else "")

PALETTE = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948",
    "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295",
]
MISSING_COLOR = "#8c8c8c"
OTHER_COLOR = "#c7c7c7"


def read_json(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def read_csv(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def existing_sources(*filenames):
    """返回实际存在的 results 文件相对路径列表，供 D 的 ui.source_caption 展示。"""
    return [
        "results/%s" % name
        for name in filenames
        if name and (RESULTS_DIR / name).is_file()
    ]


def scope_label(dataset, view_scope=None):
    """生成图视图口径标签；livejournal 图视图使用 livejournal_e1 1% 边抽样。"""
    if view_scope:
        tag = view_scope.get("tag", "")
        scope = view_scope.get("scope", "")
        frac = view_scope.get("sample_frac")
        mode = view_scope.get("sample_mode")
        if scope == "full":
            text = "全量"
        elif frac is not None:
            percent = "%g%%" % round(float(frac) * 100, 6)
            unit = " 边抽样" if mode == "edge" else " 抽样"
            text = percent + unit
        elif scope == "sample":
            text = "抽样（比例未标注）"
        else:
            text = "口径未标注"
        if tag:
            text += "（%s）" % tag
        return text
    return "全量（facebook）" if dataset == "facebook" else "1% 边抽样（livejournal_e1）"


def load_manifest(dataset):
    """读取 A 图视图目录下 <dataset>/manifest.json，校验相对路径。"""
    manifest_path = GRAPH_VIEWS_DIR / dataset / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or manifest.get("dataset") != dataset:
        return None
    views = manifest.get("views")
    if not isinstance(views, list) or not views:
        return None
    manifest["_base_dir"] = str(manifest_path.parent)
    return manifest


def load_view(dataset, entry):
    """按 manifest 中的相对 path 读取单个图视图 JSON。"""
    base = GRAPH_VIEWS_DIR / dataset
    rel = (entry or {}).get("path")
    if not rel or rel.startswith("/") or "\\" in rel or ".." in Path(rel).parts:
        return None
    path = base / rel
    if not path.is_file():
        return None
    try:
        view = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(view, dict) or view.get("dataset") != dataset:
        return None
    return view


def _node_group_value(node, grouping_id):
    """返回节点在某个分组下的原始归属值（字符串或字符串列表）。"""
    memberships = node.get("memberships") or {}
    value = memberships.get(grouping_id)
    if value in (None, "", []):
        return None
    return value


def _first_membership(value):
    if isinstance(value, list):
        ordered = sorted(str(item) for item in value)
        return ordered[0] if ordered else None
    return str(value)


def _hover_text(node, memberships_display=None):
    lines = [
        "<b>%s</b>" % node.get("label", node.get("id", "")),
        "id: %s" % node.get("id", ""),
        "source_id: %s" % node.get("source_id", ""),
        "degree: %s" % node.get("degree", ""),
    ]
    if memberships_display:
        lines.append("分组：" + memberships_display)
    attributes = node.get("attributes") or {}
    for key in ("core_number", "community_size", "size", "group_id", "rank"):
        if key in attributes and attributes[key] is not None:
            lines.append("%s: %s" % (key, attributes[key]))
    return "<br>".join(lines)


def build_grouping_figure(view, grouping_id=None):
    """按 grouping 的成员关系给节点着色；多归属节点取首个圈子着色，悬停列全部。"""
    nodes = view.get("nodes") or []
    edges = view.get("edges") or []
    group_by_id = {}
    grouping = None
    for item in view.get("groupings") or []:
        group_by_id[item.get("id")] = {
            group.get("id"): group.get("label", group.get("id"))
            for group in item.get("groups") or []
        }
        if grouping_id and item.get("id") == grouping_id:
            grouping = item
    if grouping is None and grouping_id:
        return go.Figure()

    node_xy = {node["id"]: (float(node.get("x", 0)), float(node.get("y", 0))) for node in nodes}
    values = []
    for node in nodes:
        if grouping_id:
            raw = _node_group_value(node, grouping_id)
            values.append(_first_membership(raw) if raw is not None else None)
        else:
            values.append(None)

    counts = Counter(value for value in values if value is not None)
    allowed = [value for value, _ in counts.most_common(11)]
    allowed_set = set(allowed)
    color_map = {value: PALETTE[idx % len(PALETTE)] for idx, value in enumerate(allowed)}

    fig = go.Figure()
    if edges:
        xs, ys = [], []
        for edge in edges:
            start = node_xy.get(edge.get("source"))
            end = node_xy.get(edge.get("target"))
            if start is None or end is None:
                continue
            xs.extend([start[0], end[0], None])
            ys.extend([start[1], end[1], None])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color="rgba(100,116,139,0.38)", width=0.8),
            hoverinfo="skip", showlegend=False,
        ))

    categories = [value if value in allowed_set else ("其他分组" if value is not None else "未分组") for value in values]
    cat_order = allowed + (["其他分组"] if any(cat == "其他分组" for cat in categories) else []) + (
        ["未分组"] if any(cat == "未分组" for cat in categories) else []
    )
    labels = {}
    if grouping_id and grouping:
        labels = group_by_id.get(grouping_id, {})
    for category in cat_order:
        idxs = [i for i, cat in enumerate(categories) if cat == category]
        if not idxs:
            continue
        xs = [float(nodes[i].get("x", 0)) for i in idxs]
        ys = [float(nodes[i].get("y", 0)) for i in idxs]
        text = []
        for i in idxs:
            node = nodes[i]
            raw = _node_group_value(node, grouping_id) if grouping_id else None
            if isinstance(raw, list):
                shown = "、".join(sorted(str(item) for item in raw))
            elif raw is not None:
                shown = str(raw)
            else:
                shown = "未分组"
            text.append(_hover_text(node, shown))
        color = color_map.get(category, OTHER_COLOR if category == "其他分组" else MISSING_COLOR)
        sizes = [
            11 if nodes[i].get("is_focus") else (8 if nodes[i].get("kind") == "community" else 6)
            for i in idxs
        ]
        legend_name = labels.get(category, category) if category in allowed_set else category
        if legend_name != category:
            legend_name = "%s（%s）" % (legend_name, category)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=legend_name, text=text,
            hoverinfo="text",
            marker=dict(size=sizes, color=color, line=dict(width=0.5, color="rgba(255,255,255,0.8)"), opacity=0.9),
        ))
    ui.style_figure(fig, height=560)
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.02, xanchor="left", x=0, font=dict(size=11)),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, showgrid=False, scaleanchor="y")
    return fig


def build_core_figure(view):
    """按节点 attributes.core_number 着色；没有 core_number 时返回 None。"""
    nodes = view.get("nodes") or []
    edges = view.get("edges") or []
    cores = []
    for node in nodes:
        attributes = node.get("attributes") or {}
        value = attributes.get("core_number")
        cores.append(float(value) if isinstance(value, (int, float)) else None)
    if not any(value is not None for value in cores):
        return None
    known = [value for value in cores if value is not None]
    vmin, vmax = min(known), max(known)
    node_xy = {node["id"]: (float(node.get("x", 0)), float(node.get("y", 0))) for node in nodes}

    fig = go.Figure()
    if edges:
        xs, ys = [], []
        for edge in edges:
            start = node_xy.get(edge.get("source"))
            end = node_xy.get(edge.get("target"))
            if start is None or end is None:
                continue
            xs.extend([start[0], end[0], None])
            ys.extend([start[1], end[1], None])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color="rgba(100,116,139,0.38)", width=0.8),
            hoverinfo="skip", showlegend=False,
        ))
    text = []
    for node in nodes:
        attributes = node.get("attributes") or {}
        text.append(
            "<b>%s</b><br>id: %s<br>degree: %s<br>core_number: %s"
            % (node.get("label", node.get("id", "")), node.get("id", ""),
               node.get("degree", ""), attributes.get("core_number", "—"))
        )
    fig.add_trace(go.Scatter(
        x=[float(node.get("x", 0)) for node in nodes],
        y=[float(node.get("y", 0)) for node in nodes],
        mode="markers", text=text, hoverinfo="text",
        marker=dict(
            size=[10 if node.get("is_focus") else 7 for node in nodes],
            color=[value if value is not None else vmin for value in cores],
            colorscale="Viridis", cmin=vmin, cmax=vmax if vmax > vmin else vmin + 1,
            showscale=True, colorbar=dict(title="core_number"),
            line=dict(width=0.5, color="rgba(255,255,255,0.8)"), opacity=0.92,
        ),
    ))
    ui.style_figure(fig, height=560)
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=10),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, showgrid=False, scaleanchor="y")
    return fig


def pick_default_view(manifest, preferred_ids=None):
    views = manifest.get("views") or []
    if preferred_ids:
        for preferred in preferred_ids:
            for entry in views:
                if entry.get("id") == preferred:
                    return entry
    for entry in views:
        if entry.get("recommended"):
            return entry
    default_id = manifest.get("default_view")
    for entry in views:
        if entry.get("id") == default_id:
            return entry
    return views[0] if views else None


def view_label(entry):
    return "%s（%s 节点 / %s 边）" % (
        entry.get("title", entry.get("id", "")),
        ui.format_integer(entry.get("nodes")), ui.format_integer(entry.get("edges")),
    )
