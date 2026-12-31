# -*- coding: utf-8 -*-
"""Module 1 page: LiveJournal directed bow-tie structure."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_data as data
from src import dashboard_ui as ui


REGION_ORDER = (
    "in",
    "core",
    "out",
    "tubes",
    "tendrils",
    "disconnected",
)
REGION_LABELS = {
    "in": "IN 上游",
    "core": "SCC 强连通核心",
    "out": "OUT 下游",
    "tubes": "Tubes 管状区域",
    "tendrils": "Tendrils 触须区域",
    "disconnected": "Disconnected 断开区域",
}
REGION_COLORS = {
    "in": "#38bdf8",
    "core": "#f59e0b",
    "out": "#34d399",
    "tubes": "#a78bfa",
    "tendrils": "#fb7185",
    "disconnected": "#94a3b8",
}


def _region_map(summary: dict) -> dict[str, dict]:
    return {
        item["region"]: item
        for item in (summary.get("result") or {}).get("regions") or []
    }


def _flow_matrix(summary: dict) -> np.ndarray:
    matrix = np.zeros((len(REGION_ORDER), len(REGION_ORDER)), dtype="int64")
    index = {region: position for position, region in enumerate(REGION_ORDER)}
    for item in (summary.get("result") or {}).get("flows") or []:
        source = item.get("source_region")
        target = item.get("target_region")
        if source in index and target in index:
            matrix[index[source], index[target]] = int(item.get("edge_count") or 0)
    return matrix


def build_bowtie_figure(summary: dict) -> go.Figure:
    regions = _region_map(summary)
    positions = {
        "in": (0.03, 0.36),
        "core": (0.40, 0.36),
        "out": (0.82, 0.36),
        "tubes": (0.28, 0.78),
        "tendrils": (0.58, 0.76),
        "disconnected": (0.50, 0.06),
    }
    labels = []
    colors = []
    xs = []
    ys = []
    for region in REGION_ORDER:
        item = regions.get(region) or {}
        size = int(item.get("node_count") or 0)
        labels.append(f"{REGION_LABELS[region]}<br>{size:,}")
        colors.append(REGION_COLORS[region])
        xs.append(positions[region][0])
        ys.append(positions[region][1])

    sources = []
    targets = []
    values = []
    link_colors = []
    index = {region: position for position, region in enumerate(REGION_ORDER)}
    for item in (summary.get("result") or {}).get("flows") or []:
        source = item.get("source_region")
        target = item.get("target_region")
        value = int(item.get("edge_count") or 0)
        if source in index and target in index and source != target and value > 0:
            sources.append(index[source])
            targets.append(index[target])
            values.append(value)
            link_colors.append("rgba(125, 211, 252, 0.24)")

    fig = go.Figure(
        go.Sankey(
            arrangement="fixed",
            textfont={"color": "#e0f2fe", "size": 13},
            node={
                "label": labels,
                "color": colors,
                "x": xs,
                "y": ys,
                "pad": 24,
                "thickness": 28,
                "line": {"color": "#dbeafe", "width": 1},
            },
            link={
                "source": sources,
                "target": targets,
                "value": values,
                "color": link_colors,
            },
        )
    )
    return ui.style_figure(fig, height=520)


def build_flow_heatmap(summary: dict) -> go.Figure:
    matrix = _flow_matrix(summary)
    labels = [REGION_LABELS[region] for region in REGION_ORDER]
    display = [[f"{int(value):,}" for value in row] for row in matrix]
    fig = go.Figure(
        go.Heatmap(
            z=np.log1p(matrix),
            x=labels,
            y=labels,
            text=display,
            texttemplate="%{text}",
            colorscale=[
                [0.0, "#0f172a"],
                [0.35, "#164e63"],
                [0.7, "#0e7490"],
                [1.0, "#f59e0b"],
            ],
            colorbar={"title": {"text": "log(1 + 边数)"}},
            hovertemplate=(
                "源区域：%{y}<br>目标区域：%{x}<br>"
                "有向边数：%{text}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="目标区域")
    fig.update_yaxes(title="源区域", autorange="reversed")
    return ui.style_figure(fig, height=520)


def _scope_text(summary: dict) -> str:
    scope = summary.get("scope") or {}
    tag = summary.get("tag") or "未标注"
    if scope.get("graph_scope") == "full":
        return f"全量（{tag}）"
    fraction = scope.get("sample_frac")
    if fraction is None:
        return f"抽样（{tag}）"
    unit = "边抽样" if scope.get("sample_mode") == "edge" else "抽样"
    return f"{float(fraction):.0%} {unit}（{tag}）"


def _render_region_metrics(summary: dict) -> None:
    regions = _region_map(summary)
    for start in (0, 3):
        columns = st.columns(3)
        for column, region in zip(columns, REGION_ORDER[start : start + 3]):
            item = regions.get(region) or {}
            column.metric(
                REGION_LABELS[region],
                ui.format_integer(item.get("node_count")),
                help=f"占当前输入图 {ui.format_percent(item.get('node_ratio'))}",
            )
            column.caption(
                f"占比 {ui.format_percent(item.get('node_ratio'))} · "
                f"区域内互惠率 {ui.format_percent(item.get('reciprocity_rate'))}"
            )


def _render_region_table(summary: dict) -> None:
    regions = _region_map(summary)
    rows = []
    for region in REGION_ORDER:
        item = regions.get(region) or {}
        rows.append(
            {
                "区域": REGION_LABELS[region],
                "节点数": int(item.get("node_count") or 0),
                "节点占比": 100 * float(item.get("node_ratio") or 0),
                "平均入度": float(item.get("avg_in_degree") or 0),
                "平均出度": float(item.get("avg_out_degree") or 0),
                "区域内互惠率": 100 * float(item.get("reciprocity_rate") or 0),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "节点数": st.column_config.NumberColumn(format="%d"),
            "节点占比": st.column_config.NumberColumn(format="%.2f%%"),
            "平均入度": st.column_config.NumberColumn(format="%.3f"),
            "平均出度": st.column_config.NumberColumn(format="%.3f"),
            "区域内互惠率": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )


def _render_direction_findings(summary: dict) -> None:
    labels = REGION_LABELS
    flows = [
        item
        for item in (summary.get("result") or {}).get("flows") or []
        if item.get("source_region") != item.get("target_region")
        and int(item.get("edge_count") or 0) > 0
    ]
    flows.sort(
        key=lambda item: (
            -int(item.get("edge_count") or 0),
            item.get("source_region", ""),
            item.get("target_region", ""),
        )
    )
    for item in flows[:6]:
        source = labels.get(item["source_region"], item["source_region"])
        target = labels.get(item["target_region"], item["target_region"])
        st.markdown(
            f"- **{source} → {target}：** "
            f"{ui.format_integer(item['edge_count'])} 条有向边"
        )
    st.caption(
        "以上是有向关系在区域之间的结构连接数量，用来描述潜在可达方向，"
        "不代表平台真实信息转发或真实传播链。"
    )


def render(dataset: str) -> None:
    if dataset not in ui.DATASET_NAMES:
        raise ValueError(f"不支持的数据集：{dataset}")
    if dataset != "livejournal":
        st.info("有向领结模型只适用于 LiveJournal 有向关注网络。")
        return

    result = data.load_bowtie_results(dataset)
    summary = result.get("summary")
    if not isinstance(summary, dict):
        ui.empty_state(result.get("source"), "领结结果缺失或不符合统一契约")
        return

    result_body = summary.get("result") or {}
    main_scc = result_body.get("main_scc") or {}
    checks = result_body.get("checks") or {}
    if checks.get("matches_input_nodes") is not True:
        st.error("领结分区节点数之和与输入节点数不一致，结果不可用于正式展示。")
        return

    st.subheader("有向领结结构：LiveJournal")
    ui.scope_line(_scope_text(summary))
    st.caption(
        "SCC 为有向强连通分量；其余区域按能否进入主 SCC、能否由主 SCC 到达，"
        "以及是否形成 IN→Tube→OUT 路径进行互斥分类。"
    )

    top = st.columns(4)
    top[0].metric("输入节点", ui.format_integer(summary.get("input", {}).get("vertices")))
    top[1].metric("主 SCC 节点", ui.format_integer(main_scc.get("node_count")))
    top[2].metric("主 SCC 占比", ui.format_percent(main_scc.get("node_ratio")))
    top[3].metric("全局互惠率", ui.format_percent(result_body.get("global_reciprocity_rate")))

    _render_region_metrics(summary)
    st.markdown("#### 领结结构图")
    st.plotly_chart(
        build_bowtie_figure(summary),
        width="stretch",
        theme=None,
    )
    st.caption(
        f"共识别 {ui.format_integer(result_body.get('scc_count'))} 个强连通分量；"
        "箭头的宽度表示相邻区域之间的有向边数。"
    )

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.markdown("#### 跨区域有向连接矩阵")
        st.plotly_chart(
            build_flow_heatmap(summary),
            width="stretch",
            theme=None,
        )
    with right:
        st.markdown("#### 跨区域连接方向")
        _render_direction_findings(summary)
        st.markdown("#### 主 SCC")
        st.metric("SCC 内部有向边", ui.format_integer(main_scc.get("internal_directed_edges")))
        st.caption(main_scc.get("selection_rule", "主核心选择规则未标注"))

    st.markdown("#### 六区域统计")
    _render_region_table(summary)
    st.markdown("#### 规模最大的强连通分量")
    top_sccs = pd.DataFrame(result_body.get("top_sccs") or [])
    if not top_sccs.empty:
        top_sccs = top_sccs.rename(
            columns={
                "scc_id": "SCC 标识",
                "node_count": "节点数",
                "internal_directed_edges": "内部有向边",
                "is_main_scc": "是否主核心",
            }
        )
        st.dataframe(top_sccs.head(10), hide_index=True, width="stretch")

    for limitation in summary.get("limitations") or []:
        st.caption(f"限制：{limitation}")
    ui.source_caption([result.get("source")])
