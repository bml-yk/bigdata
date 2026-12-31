# -*- coding: utf-8 -*-
"""B 页面：连接与核心结构。

`render(dataset)` 由 D 的公共导航调用；格式化、空结果、来源与图表样式统一复用
`src/dashboard_ui.py`。k-core 固定标明“无向投影”口径；Facebook 无向图不讲强连通；
LiveJournal 全量弱连通与 1% 抽样的弱/强连通分开呈现，不混用数字。
"""
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_ui as ui

from . import _b_shared as shared


def _plot_chart(fig):
    ui.render_plotly(fig)


def _core_layer_figure(df, title, scope_caption):
    if df.empty or "core" not in df.columns or "node_count" not in df.columns:
        return None
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["core"].astype(str),
        y=df["node_count"].astype(float),
        name="该层节点数",
        marker_color=shared.PALETTE[0],
        hovertemplate="core=%{x}<br>节点数=%{y:,}<extra></extra>",
    ))
    if "nodes_remaining" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["core"].astype(str), y=df["nodes_remaining"].astype(float),
            mode="lines+markers", name="≥ 该 core 的节点数",
            line=dict(color=shared.PALETTE[1]),
            hovertemplate="core≥%{x}<br>节点数=%{y:,}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        yaxis=dict(type="log", title="节点数（log）"),
        xaxis=dict(title="core number（无向投影）"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0),
    )
    if scope_caption:
        fig.add_annotation(
            text=scope_caption, xref="paper", yref="paper", x=0, y=1.08,
            showarrow=False, font=dict(size=11, color="#475569"), align="left",
        )
    return ui.style_figure(fig, height=380)


def _render_core_network(dataset, preferred_ids=None):
    manifest = shared.load_manifest(dataset)
    if manifest is None:
        ui.empty_state(shared.graph_views_display(dataset, "manifest.json"))
        return
    entries = manifest.get("views") or []
    if not entries:
        ui.empty_state(shared.graph_views_display(dataset, "manifest.json"))
        return

    # 优先选择包含 core_number 属性的视图
    candidates = []
    for entry in entries:
        view = shared.load_view(dataset, entry)
        if view is not None and any(
            isinstance((node.get("attributes") or {}).get("core_number"), (int, float))
            for node in view.get("nodes") or []
        ):
            candidates.append((entry, view))
    if not candidates:
        ui.empty_state(shared.graph_views_display(dataset) + "（视图未包含 core_number）")
        return

    labels = [shared.view_label(entry) for entry, _ in candidates]
    default_index = 0
    if preferred_ids:
        for i, (entry, _) in enumerate(candidates):
            if entry.get("id") in preferred_ids:
                default_index = i
                break
    idx = st.selectbox(
        "展示视图（节点颜色 = 无向投影 core_number）",
        options=list(range(len(candidates))), index=default_index,
        format_func=lambda i: labels[i], key="b_core_view_%s" % dataset,
    )
    entry, view = candidates[idx]
    fig = shared.build_core_figure(view)
    if fig is None:
        ui.empty_state(shared.graph_views_display(dataset) + "（视图未包含 core_number）")
        return
    _plot_chart(fig)
    view_scope = view.get("scope") or entry.get("scope") or {}
    selection = view_scope.get("selection", "")
    text = "展示视图：%s｜口径：%s｜节点颜色为全图无向投影 core_number" % (
        entry.get("title", view.get("view_id", "")),
        shared.scope_label(dataset, view_scope),
    )
    if selection:
        text += "｜选择规则：%s" % selection
    st.caption(text)


def _render_facebook():
    components = shared.read_json("facebook_components_summary.json")
    kcore = shared.read_json("facebook_kcore_summary.json")
    if not components or not kcore:
        if not ui.is_formal_mode():
            ui.page_heading("连接与核心结构")
        ui.empty_state([
            "results/facebook_components_summary.json",
            "results/facebook_kcore_summary.json",
        ])
        return

    ui.page_heading("连接与核心结构")
    ui.scope_line("全量无向 Facebook 好友图（facebook_combined）｜k-core：无向投影｜弱连通：无向连通（与弱连通等价）｜抽样比例：100%")

    weak = components.get("weak") or {}
    cols = st.columns(4)
    cols[0].metric(
        "节点数",
        ui.format_integer(components.get("nodes")),
        delta="边数 %s" % ui.format_integer(components.get("input_edges")),
    )
    cols[1].metric("最大 core", ui.format_integer(kcore.get("max_core")))
    cols[2].metric(
        "最大 core 节点数",
        ui.format_integer(kcore.get("max_core_nodes")),
        delta="占比 %s" % ui.format_percent(kcore.get("max_core_ratio")),
    )
    cols[3].metric(
        "弱连通分量数",
        ui.format_integer(weak.get("count")),
        delta="最大占 %s" % ui.format_percent(weak.get("biggest_ratio")),
    )
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "Facebook 是无向好友图：弱连通与无向连通等价，最大弱连通分量覆盖 100%% 节点；"
            "强连通在该口径下没有分析意义，未计算。"
            "k-core 在全图无向投影上计算（自环 %s，无向边 %s 条）。"
            % (
                ui.format_integer(kcore.get("self_loops_removed")),
                ui.format_integer(kcore.get("undirected_edges")),
            )
        )

    manifest = shared.load_manifest("facebook")
    if manifest is not None or not ui.is_formal_mode():
        st.markdown("#### 核心结构网络")
        _render_core_network("facebook")

    st.markdown("#### k-core 核心层结构")
    sizes = shared.read_csv("facebook_kcore_sizes.csv")
    fig = _core_layer_figure(
        sizes, "Facebook 全量 · 无向投影 k-core 层规模",
        "算法：networkx k-core（无向投影）｜范围：facebook 全量｜抽样比例：100%",
    )
    if fig is None:
        ui.empty_state("results/facebook_kcore_sizes.csv")
    else:
        _plot_chart(fig)
    with st.expander("核心层明细（全部 core 层）", expanded=False):
        if sizes.empty:
            ui.empty_state("results/facebook_kcore_sizes.csv")
        else:
            st.dataframe(sizes, width="stretch", hide_index=True)
    ui.source_caption(shared.existing_sources(
        "facebook_components_summary.json", "facebook_kcore_summary.json", "facebook_kcore_sizes.csv",
    ))


def _render_livejournal():
    full = shared.read_json("livejournal_components_summary.json")
    e1 = shared.read_json("livejournal_e1_components_summary.json")
    if not full or not e1:
        if not ui.is_formal_mode():
            ui.page_heading("连接与核心结构")
        ui.empty_state([
            "results/livejournal_components_summary.json",
            "results/livejournal_e1_components_summary.json",
        ])
        return

    ui.page_heading("连接与核心结构")
    ui.scope_line("全量 LiveJournal 为有向关注网络；k-core 与 LPA 相关分析仅使用 livejournal_e1（1% 边抽样）的无向简单投影，两者数字不得混用。")

    full_base = shared.read_json("livejournal_summary.json") or {}
    e1_kcore = shared.read_json("livejournal_e1_kcore_summary.json") or {}

    st.markdown("##### 全量 LiveJournal（有向，4,847,571 节点 / 68,993,773 边）")
    full_weak = full.get("weak") or {}
    cols = st.columns(4)
    cols[0].metric("最大出度", ui.format_integer(full_base.get("max_out_degree")))
    cols[1].metric("最大入度", ui.format_integer(full_base.get("max_in_degree")))
    cols[2].metric("平均出度", ui.format_decimal(full_base.get("avg_out_degree")))
    cols[3].metric(
        "弱连通分量数",
        ui.format_integer(full_weak.get("count")),
        delta="最大占 %s" % ui.format_percent(full_weak.get("biggest_ratio")),
    )
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "全量弱连通：最大弱连通分量 %s 节点（%s），节点总数 %s；"
            "全量强连通未运行（跳过原因：%s），不能拿 1%% 抽样的强连通数字充当全量结论。"
            % (
                ui.format_integer(full_weak.get("biggest")),
                ui.format_percent(full_weak.get("biggest_ratio")),
                ui.format_integer(full.get("nodes")),
                full.get("strong_skip_reason") or "未记录",
            )
        )
        st.caption(
            "抽样口径：1%% 边抽样（原始有向边 %s，无向简单投影 %s 边，删自环 %s）｜"
            "算法：Spark 连通分量 / networkx k-core"
            % (
                ui.format_integer(e1.get("directed_edges")),
                ui.format_integer(e1.get("undirected_projection_edges")),
                ui.format_integer((e1.get("kcore") or {}).get("self_loops_removed")),
            )
        )

    st.markdown("##### livejournal_e1（1% 边抽样，无向投影）")
    weak = e1.get("weak") or {}
    strong = e1.get("strong") or {}
    cols = st.columns(4)
    cols[0].metric("弱连通分量数", ui.format_integer(weak.get("count")))
    cols[1].metric(
        "最大弱分量",
        ui.format_integer(weak.get("biggest")),
        delta="占比 %s" % ui.format_percent(weak.get("biggest_ratio")),
    )
    cols[2].metric("强连通分量数", ui.format_integer(strong.get("count")))
    cols[3].metric(
        "最大强分量",
        ui.format_integer(strong.get("biggest")),
        delta="占比 %s" % ui.format_percent(strong.get("biggest_ratio")),
    )
    cols = st.columns(3)
    cols[0].metric("最大强分量 / 最大弱分量", ui.format_decimal(e1.get("strong_over_weak")))
    cols[1].metric("最大 core", ui.format_integer(e1_kcore.get("max_core")))
    cols[2].metric(
        "最大 core 节点数",
        ui.format_integer(e1_kcore.get("max_core_nodes")),
        delta="占比 %s" % ui.format_percent(e1_kcore.get("max_core_ratio")),
    )

    manifest = shared.load_manifest("livejournal")
    if manifest is not None or not ui.is_formal_mode():
        st.markdown("#### 核心结构网络")
        _render_core_network("livejournal")

    st.markdown("#### k-core 核心层结构（livejournal_e1，无向投影）")
    sizes = shared.read_csv("livejournal_e1_kcore_sizes.csv")
    fig = _core_layer_figure(
        sizes, "livejournal_e1（1% 边抽样）· 无向投影 k-core 层规模",
        "算法：networkx k-core（无向投影）｜范围：livejournal_e1，1% 边抽样｜仅适用于 1% 抽样",
    )
    if fig is None:
        ui.empty_state("results/livejournal_e1_kcore_sizes.csv")
    else:
        _plot_chart(fig)
    with st.expander("核心层明细（全部 core 层）", expanded=False):
        if sizes.empty:
            ui.empty_state("results/livejournal_e1_kcore_sizes.csv")
        else:
            st.dataframe(sizes, width="stretch", hide_index=True)
    ui.source_caption(shared.existing_sources(
        "livejournal_components_summary.json", "livejournal_summary.json",
        "livejournal_e1_components_summary.json", "livejournal_e1_kcore_summary.json",
        "livejournal_e1_kcore_sizes.csv",
    ))


def render(dataset):
    """D 的公共导航调用入口：dataset ∈ {facebook, livejournal}。"""
    if dataset == "facebook":
        _render_facebook()
    elif dataset == "livejournal":
        _render_livejournal()
    else:
        ui.empty_state("dataset=%s" % dataset)
        if not ui.is_formal_mode():
            st.caption("未知数据集：%s" % dataset)
