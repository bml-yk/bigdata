# -*- coding: utf-8 -*-
"""C 页面：节点与影响力。

只读取 C 的正式 PageRank 汇总和 A 的图视图。页面以重点节点邻居图为中心，
对比度数、PageRank 与 k-core，并明确区分直接连接数、邻居质量与核心层。
本模块不计算/改写 PageRank，不直接写 results/graph_views/，也不把度数冒充
PageRank；图视图中缺少 pagerank 属性时显示“暂无结果”。
"""
from __future__ import annotations

import copy
import html
import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_graph as graph
from src import dashboard_ui as ui
from src.dashboard_pages._node_profile_panel import render_node_profile_panel


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT_DIR / "results"
GRAPH_VIEWS_DIR = RESULTS_DIR / "graph_views"

SUMMARY_FILES = {
    "facebook": "facebook_pagerank_summary.json",
    "livejournal": "livejournal_e1_pagerank_summary.json",
}


def _read_json(filename: str):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def load_summary(dataset: str) -> dict | None:
    """读取并校验 C 的 PageRank 汇总；损坏或缺字段时关闭式返回 None。"""
    filename = SUMMARY_FILES.get(dataset)
    if filename is None:
        return None
    payload = _read_json(filename)
    if payload is None or payload.get("dataset") != dataset:
        return None
    required_numbers = (
        "nodes",
        "edges",
        "damping_factor",
        "max_iterations",
        "iterations",
        "convergence_threshold",
        "score_sum",
        "score_min",
        "score_max",
    )
    if any(not _finite_number(payload.get(key)) for key in required_numbers):
        return None
    if int(payload["nodes"]) <= 0 or int(payload["edges"]) < 0:
        return None
    if not isinstance(payload.get("algorithm"), str) or not payload["algorithm"]:
        return None
    if not isinstance(payload.get("graph_type"), str) or not payload["graph_type"]:
        return None
    if not isinstance(payload.get("scope_label"), str) or not payload["scope_label"]:
        return None
    if not isinstance(payload.get("converged"), bool):
        return None
    return {**payload, "_source": "results/" + filename}


def _node_score(node: dict):
    value = (node.get("attributes") or {}).get("pagerank")
    if not _finite_number(value) or float(value) < 0.0:
        return None
    return float(value)


def _eligible_nodes(view: dict) -> list[dict]:
    return [
        node
        for node in view.get("nodes") or []
        if node.get("kind") == "person" and _node_score(node) is not None
    ]


def _degree_value(node: dict) -> float:
    value = node.get("degree")
    return float(value) if _finite_number(value) else 0.0


def _stable_node_id(node: dict) -> str:
    return str(node.get("source_id", node.get("id", "")))


def ranked_nodes(view: dict, metric: str = "pagerank") -> list[dict]:
    """按指定指标稳定排序，只在当前 A 图视图内排名。"""
    nodes = _eligible_nodes(view)
    if metric == "degree":
        return sorted(
            nodes,
            key=lambda node: (
                -_degree_value(node),
                -(_node_score(node) or 0.0),
                _stable_node_id(node),
            ),
        )
    return sorted(
        nodes,
        key=lambda node: (-(_node_score(node) or 0.0), _stable_node_id(node)),
    )


def _rank_map(view: dict) -> dict[str, dict[str, int]]:
    pr = {str(node["id"]): i for i, node in enumerate(ranked_nodes(view, "pagerank"), 1)}
    degree = {str(node["id"]): i for i, node in enumerate(ranked_nodes(view, "degree"), 1)}
    return {"pagerank": pr, "degree": degree}


def _neighbor_ids(view: dict, selected_id: str) -> set[str]:
    neighbors = set()
    for edge in view.get("edges") or []:
        source, target = str(edge.get("source")), str(edge.get("target"))
        if source == selected_id:
            neighbors.add(target)
        elif target == selected_id:
            neighbors.add(source)
    return neighbors


def build_neighborhood_view(view: dict, selected_id: str) -> dict:
    """从 A 的展示视图派生所选节点的一跳邻域，只改内存副本。"""
    selected_id = str(selected_id)
    included = _neighbor_ids(view, selected_id) | {selected_id}
    nodes = []
    for node in view.get("nodes") or []:
        if str(node["id"]) not in included:
            continue
        item = copy.deepcopy(node)
        item["is_focus"] = str(item["id"]) == selected_id
        nodes.append(item)
    edges = [
        copy.deepcopy(edge)
        for edge in view.get("edges") or []
        if str(edge.get("source")) in included and str(edge.get("target")) in included
    ]
    return {
        **view,
        "nodes": nodes,
        "edges": edges,
        "groupings": [],
        "view_summary": {"nodes": len(nodes), "edges": len(edges)},
    }


def build_focus_figure(view: dict, selected_id: str) -> go.Figure:
    """用 A 的可复用网络图组件绘制所选节点的一跳邻居图。"""
    neighborhood = build_neighborhood_view(view, selected_id)
    fig = graph.build_network_figure(neighborhood, grouping_id=None)
    for trace in fig.data:
        trace.showlegend = False
    selected = next(
        (node for node in neighborhood["nodes"] if str(node["id"]) == str(selected_id)),
        None,
    )
    if selected is not None:
        label = str(selected.get("label", selected.get("source_id", selected["id"])))
        fig.add_trace(
            go.Scatter(
                x=[float(selected["x"])],
                y=[float(selected["y"])],
                mode="markers",
                name="所选节点",
                marker={
                    "size": 24,
                    "symbol": "star",
                    "color": "#fbbf24",
                    "line": {"width": 2.5, "color": "#FFFFFF"},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=float(selected["x"]),
            y=float(selected["y"]),
            text="所选节点 <b>%s</b>" % html.escape(label),
            showarrow=False,
            yshift=20,
            bgcolor="rgba(255,255,255,0.96)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            borderpad=4,
            font={"color": "#0F172A", "size": 12},
        )
    fig.update_layout(
        title={
            "text": "所选节点的一跳邻居网络（A 离线布局，不重新布局）",
            "x": 0,
            "xanchor": "left",
        }
    )
    ui.style_figure(fig, height=560)
    fig.update_layout(
        margin={"l": 80, "r": 24, "t": 72, "b": 18},
    )
    return fig


def build_comparison_figure(view: dict, selected_id: str) -> go.Figure:
    """在 A 当前展示视图内对比度数与 PageRank。"""
    nodes = ranked_nodes(view, "pagerank")
    directed = bool(view.get("directed"))
    hover = []
    for node in nodes:
        attributes = node.get("attributes") or {}
        hover.append(
            "<b>节点 %s</b><br>关系度数：%s<br>PageRank：%.8f"
            % (
                node.get("label", node.get("source_id", node["id"])),
                ui.format_integer(node.get("degree")),
                _node_score(node) or 0.0,
            )
            + (
                "<br>入度：%s｜出度：%s"
                % (
                    ui.format_integer(attributes.get("in_degree")),
                    ui.format_integer(attributes.get("out_degree")),
                )
                if directed
                else ""
            )
        )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[_degree_value(node) for node in nodes],
            y=[_node_score(node) for node in nodes],
            mode="markers",
            name="当前展示视图节点",
            text=hover,
            hoverinfo="text",
            marker={
                "size": 9,
                "color": [_node_score(node) for node in nodes],
                "colorscale": "Tealgrn",
                "showscale": True,
                "colorbar": {"title": "PageRank"},
                "line": {"width": 0.6, "color": "rgba(255,255,255,0.72)"},
                "opacity": 0.88,
            },
        )
    )
    selected = next((node for node in nodes if str(node["id"]) == str(selected_id)), None)
    if selected is not None:
        fig.add_trace(
            go.Scatter(
                x=[_degree_value(selected)],
                y=[_node_score(selected)],
                mode="markers",
                name="所选节点",
                text=[str(selected.get("label", selected["id"]))],
                textposition="top center",
                marker={
                    "size": 20,
                    "symbol": "star",
                    "color": "#fbbf24",
                    "line": {"width": 2, "color": "#fff7d6"},
                },
                hovertemplate="所选节点 %{text}<extra></extra>",
            )
        )
    x_label = "节点总度数（展示视图内，入度 + 出度）" if directed else "无向度（展示视图内）"
    fig.update_layout(
        title={
            "text": "度数 ≠ PageRank：直接连接数与邻居质量对比",
            "font": {"size": 16},
        },
        xaxis={"title": x_label, "type": "log" if min(_degree_value(n) for n in nodes) > 0 else "linear"},
        yaxis={"title": "PageRank（当前计算范围，总和 = 1）", "type": "log"},
        legend={"orientation": "h", "y": -0.22, "x": 0},
    )
    return ui.style_figure(fig, height=450)


def comparison_rows(view: dict, limit: int | None = None) -> pd.DataFrame:
    """返回当前视图的指标对比表，不写回任何结果文件。"""
    directed = bool(view.get("directed"))
    rows = []
    for rank, node in enumerate(ranked_nodes(view, "pagerank"), 1):
        attributes = node.get("attributes") or {}
        row = {
            "排名": rank,
            "节点": str(node.get("label", node.get("source_id", node["id"]))),
            "无向度": int(_degree_value(node)) if not directed else None,
            "入度": attributes.get("in_degree") if directed else None,
            "出度": attributes.get("out_degree") if directed else None,
            "PageRank": float(_node_score(node) or 0.0),
            "core number（无向投影）": attributes.get("core_number"),
        }
        rows.append(row)
    if directed:
        rows_columns = [
            "排名",
            "节点",
            "入度",
            "出度",
            "PageRank",
            "core number（无向投影）",
        ]
    else:
        rows_columns = [
            "排名",
            "节点",
            "无向度",
            "PageRank",
            "core number（无向投影）",
        ]
    frame = pd.DataFrame(rows, columns=rows_columns)
    return frame if limit is None else frame.head(limit)


def _format_score(value) -> str:
    return ui.MISSING_TEXT if not _finite_number(value) else f"{float(value):.8f}"


def _format_metric_score(value) -> str:
    """顶部指标卡使用较短精度，避免窄卡片把小数截成省略号。"""
    return ui.MISSING_TEXT if not _finite_number(value) else f"{float(value):.6f}"


def _plot_chart(fig) -> None:
    ui.render_plotly(fig)


def _algorithm_caption(summary: dict) -> str:
    return (
        "算法：%s（%s）｜阻尼系数=%s，重置概率=%s，最大迭代=%s，容差=%s｜"
        "实际 %s 轮，%s｜悬挂节点=%s（%s）｜归一化=%s"
        % (
            summary.get("algorithm", "PageRank"),
            summary.get("implementation", "未标注"),
            ui.format_decimal(summary.get("damping_factor")),
            ui.format_decimal(summary.get("reset_probability")),
            ui.format_integer(summary.get("max_iterations")),
            summary.get("convergence_threshold", ui.MISSING_TEXT),
            ui.format_integer(summary.get("iterations")),
            "已收敛" if summary.get("converged") else "未达到收敛阈值",
            ui.format_integer(summary.get("dangling_nodes")),
            summary.get("dangling_node_policy", "口径未标注"),
            summary.get("score_normalization", "未标注"),
        )
    )


def _load_eligible_views(dataset: str):
    manifest = graph.load_manifest(GRAPH_VIEWS_DIR, dataset)
    if manifest is None:
        return None
    candidates = []
    for entry in manifest.get("views") or []:
        view = graph.load_view(GRAPH_VIEWS_DIR, dataset, entry)
        if view is not None and _eligible_nodes(view):
            candidates.append((entry, view))
    return candidates


def _render_selected_metrics(view: dict, selected: dict, ranks: dict, total: int) -> None:
    attributes = selected.get("attributes") or {}
    directed = bool(view.get("directed"))
    rows = [
        ("PageRank", _format_score(_node_score(selected))),
        (
            "视图内 PageRank",
            "%s / %s" % (
                ranks["pagerank"][str(selected["id"])],
                total,
            ),
        ),
    ]
    if directed:
        rows.extend([
            ("出度", ui.format_integer(attributes.get("out_degree"))),
            ("入度", ui.format_integer(attributes.get("in_degree"))),
        ])
    else:
        rows.append(("无向度", ui.format_integer(selected.get("degree"))))
    rows.append((
        "core number",
        ui.format_integer(attributes.get("core_number")),
    ))
    node_label = str(
        selected.get("label", selected.get("source_id", selected["id"]))
    )
    rank = ranks["pagerank"][str(selected["id"])]
    degree_rank = ranks["degree"][str(selected["id"])]
    grid = "".join(
        '<div class="sn-detail-row"><span>%s</span><strong>%s</strong></div>'
        % (html.escape(label), html.escape(str(value)))
        for label, value in rows
    )
    st.markdown(
        """
        <div class="sn-detail-card">
          <div class="sn-detail-head">
            <div>
              <div class="sn-detail-kicker">SELECTED NODE</div>
              <div class="sn-detail-node">%s</div>
            </div>
            <span class="sn-rank-badge">PageRank #%s</span>
          </div>
          <div class="sn-detail-grid">%s</div>
          <div class="sn-structure-summary">
            <b>结构摘要</b><br>
            当前视图内 PageRank 第 %s / %s，度数第 %s / %s。
            PageRank 反映邻居结构，不等同于好友数量。
          </div>
        </div>
        """
        % (
            html.escape(node_label),
            rank,
            grid,
            rank,
            total,
            degree_rank,
            total,
        ),
        unsafe_allow_html=True,
    )


def render(dataset: str) -> None:
    """D 的公共导航调用入口：dataset ∈ {facebook, livejournal}。"""
    if dataset not in ui.DATASET_NAMES:
        raise ValueError(f"不支持的数据集：{dataset}")

    summary_result = load_summary(dataset)
    if summary_result is None:
        if not ui.is_formal_mode():
            ui.page_heading("节点与影响力")
        ui.empty_state("results/" + SUMMARY_FILES.get(dataset, ""))
        return

    candidates = _load_eligible_views(dataset)
    if not candidates:
        if not ui.is_formal_mode():
            ui.page_heading("节点与影响力")
        ui.empty_state(
            "results/graph_views/%s/manifest.json（节点属性需包含 pagerank）" % dataset
        )
        return

    summary = summary_result
    ui.page_heading("节点与影响力")
    ui.scope_line(summary["scope_label"])
    top = summary.get("top_node") or {}

    columns = st.columns(4)
    columns[0].metric("计算节点数", ui.format_integer(summary.get("nodes")))
    columns[1].metric("计算边数", ui.format_integer(summary.get("edges")))
    columns[2].metric(
        "最高 PageRank",
        _format_metric_score(top.get("score", summary.get("score_max"))),
    )
    columns[3].metric("最高节点", ui.format_integer(top.get("node_id")))
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(_algorithm_caption(summary))
        st.caption(
            "PageRank 得分仅在“%s”范围内归一为总和 1；它不是跨范围可比的绝对分数，"
            "更不是对个人的绝对重要性评价。" % summary.get("scope_label", "当前范围")
        )

    entry_labels = [
        "A 展示图：%s（%s 节点 / %s 边）"
        % (
            entry.get("title", entry.get("id", view.get("view_id", ""))),
            ui.format_integer(len(view.get("nodes") or [])),
            ui.format_integer(len(view.get("edges") or [])),
        )
        for entry, view in candidates
    ]
    default_index = 0
    recommended = [i for i, (entry, _) in enumerate(candidates) if entry.get("recommended")]
    if recommended:
        default_index = recommended[0]
    selected_view_index = st.selectbox(
        "展示视图（来自 A 的图视图）",
        options=list(range(len(candidates))),
        index=default_index,
        format_func=lambda index: entry_labels[index],
        key="c_influence_view_%s" % dataset,
    )
    entry, view = candidates[selected_view_index]
    st.caption(
        "说明：下方交互图是 A 的有限展示视图；所选节点的 PageRank 分数取自上述完整计算范围，"
        "视图内排名与 Top 10 只在该展示子集内比较，不替代顶部全范围结果。"
    )
    total = len(_eligible_nodes(view))
    ranks = _rank_map(view)

    control_left, control_right = st.columns([1, 2])
    with control_left:
        ranking_basis = st.radio(
            "重点节点排序依据",
            options=["PageRank", "度数"],
            horizontal=True,
            key="c_influence_basis_%s_%s" % (dataset, view.get("view_id", "")),
        )
    ordered_nodes = ranked_nodes(view, "degree" if ranking_basis == "度数" else "pagerank")
    node_labels = {
        str(node["id"]): "节点 %s｜PageRank %.8f｜关系度 %s"
        % (
            node.get("label", node.get("source_id", node["id"])),
            _node_score(node) or 0.0,
            ui.format_integer(node.get("degree")),
        )
        for node in ordered_nodes
    }
    with control_right:
        selected_node_id = st.selectbox(
            "选择重点节点",
            options=[str(node["id"]) for node in ordered_nodes],
            format_func=lambda node_id: node_labels[node_id],
            key="c_influence_node_%s_%s" % (dataset, view.get("view_id", "")),
        )
    selected = next(node for node in ordered_nodes if str(node["id"]) == selected_node_id)

    left, right = st.columns([1.75, 1], gap="large")
    with left:
        st.markdown("#### 重点节点邻居图")
        neighborhood_view = build_neighborhood_view(view, selected_node_id)
        st.caption(
            "图中只显示所选节点（金色星标）及 %s 个一跳邻居，共 %s 节点 / %s 边；"
            "坐标沿用 A 的离线归一化布局，不触发浏览器重布局。"
            % (
                ui.format_integer(max(0, len(neighborhood_view["nodes"]) - 1)),
                ui.format_integer(neighborhood_view["view_summary"]["nodes"]),
                ui.format_integer(neighborhood_view["view_summary"]["edges"]),
            )
        )
        _plot_chart(build_focus_figure(view, selected_node_id))
        if view.get("directed"):
            st.caption("连线箭头表示关注方向；截取邻居图后仍保留原方向，不把有向关系改名为无向度。")
    with right:
        _render_selected_metrics(view, selected, ranks, total)
        st.caption("当前视图中该节点的 k-core 与度数来自 A 图视图中的正式分析属性。")

    render_node_profile_panel(
        dataset,
        view,
        selected_node_id,
        key_prefix="g_influence",
    )

    st.markdown("#### 指标对比：度数与 PageRank")
    plot_column, table_column = st.columns([1.35, 1], gap="large")
    with plot_column:
        _plot_chart(build_comparison_figure(view, selected_node_id))
        st.caption(
            "横轴是 A 当前展示视图内的关系度数，纵轴是 C 在当前 PageRank 计算范围内的得分；"
            "图中每个点是一个可解释的节点，金色星标为当前所选节点。"
        )
    with table_column:
        k = min(10, total)
        top_pr = {str(node["id"]) for node in ranked_nodes(view, "pagerank")[:k]}
        top_degree = {str(node["id"]) for node in ranked_nodes(view, "degree")[:k]}
        overlap = len(top_pr & top_degree)
        st.markdown("**当前展示视图 Top %d（按 PageRank）**" % k)
        top_frame = comparison_rows(view, limit=k).drop(
            columns=["core number（无向投影）"], errors="ignore"
        )
        st.dataframe(
            top_frame,
            hide_index=True,
            width="stretch",
            height=390,
            column_config={
                "PageRank": st.column_config.NumberColumn("PageRank", format="%.8f")
            },
        )
        st.caption(
            "PageRank 与度数前 %d 名重合 **%d / %d**；差异本身说明两种指标衡量的是不同结构含义。"
            % (k, overlap, k)
        )

    st.info(
        "**度数与 PageRank 的区别：** 度数只数“直接连接了多少邻居”；"
        "Facebook 使用无向度。PageRank 还会考虑邻居本身的连接结构，并沿有向边方向传播权重；"
        "LiveJournal 必须区分入度和出度。高度数节点不一定 PageRank 最高，"
        "PageRank 高也不等于“最重要的人”，它只是在当前图、当前范围和当前参数下的相对排序。"
    )

    with st.expander("当前展示视图全部节点指标（按 PageRank 排序）", expanded=False):
        st.dataframe(
            comparison_rows(view),
            hide_index=True,
            width="stretch",
            height=420,
            column_config={
                "PageRank": st.column_config.NumberColumn("PageRank", format="%.8f")
            },
        )
        st.caption(
            "若“core number（无向投影）”为空，表示 A 当前图视图尚未合并 B 的节点级 k-core 属性，"
            "该列在节点卡片中显示为“暂无结果”，不代表 core=0。"
        )

    ui.source_caption(
        [
            summary_result["_source"],
            "results/graph_views/%s/manifest.json" % dataset,
        ]
    )
