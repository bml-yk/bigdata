# -*- coding: utf-8 -*-
"""B 页面：连接与核心结构。

`render(dataset)` 由 D 的公共导航调用。
k-core 固定标明“无向投影”口径；Facebook 无向图不讲强连通；
LiveJournal 全量弱连通与 1% 抽样的弱/强连通分开呈现，不混用数字。
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import _b_shared as shared


def _plot_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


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
        height=380,
        margin=dict(l=10, r=10, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(type="log", title="节点数（log）"),
        xaxis=dict(title="core number（无向投影）"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0),
    )
    if scope_caption:
        fig.add_annotation(
            text=scope_caption, xref="paper", yref="paper", x=0, y=1.08,
            showarrow=False, font=dict(size=11, color="#666666"), align="left",
        )
    return fig


def _render_core_network(dataset, preferred_ids=None):
    manifest = shared.load_manifest(dataset)
    if manifest is None:
        st.info("暂无结果")
        st.caption(
            "尚未找到 A 生成的图视图（results/graph_views/%s/manifest.json）。"
            "核心结构网络由 A 合并 B 的分析层 core_assignments 后生成。" % dataset
        )
        return
    entries = manifest.get("views") or []
    if not entries:
        st.info("暂无结果")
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
        st.info("暂无结果")
        st.caption("当前图视图尚未包含 core_number 字段（等待 A 将 B 的 core_assignments 合并进网络视图）。")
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
        st.info("暂无结果")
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
    st.subheader("连接与核心结构")
    st.caption("口径：全量无向 Facebook 好友图（facebook_combined）｜k-core：无向投影｜弱连通：无向连通（与弱连通等价）｜抽样比例：100%")
    components = shared.read_json("facebook_components_summary.json") or {}
    kcore = shared.read_json("facebook_kcore_summary.json") or {}
    if not components or not kcore:
        st.info("暂无结果")
        return

    weak = components.get("weak") or {}
    cols = st.columns(4)
    cols[0].metric("节点 / 边", "%s / %s" % (
        shared.fmt_int(components.get("nodes", 0)), shared.fmt_int(components.get("input_edges", 0)),
    ))
    cols[1].metric("最大 core", shared.fmt_int(kcore.get("max_core", 0)))
    cols[2].metric("最大 core 节点数", "%s（%s）" % (
        shared.fmt_int(kcore.get("max_core_nodes", 0)), shared.fmt_pct(kcore.get("max_core_ratio"), 2),
    ))
    cols[3].metric("弱连通分量数", "%s（最大占 %s）" % (
        shared.fmt_int(weak.get("count", 0)), shared.fmt_pct(weak.get("biggest_ratio"), 2),
    ))
    st.caption(
        "Facebook 是无向好友图：弱连通与无向连通等价，最大弱连通分量覆盖 100%% 节点；"
        "强连通在该口径下没有分析意义，未计算。"
        "k-core 在全图无向投影上计算（自环 %s，无向边 %s 条）。"
        % (shared.fmt_int(kcore.get("self_loops_removed", 0)), shared.fmt_int(kcore.get("undirected_edges", 0)))
    )

    st.markdown("#### 核心结构网络")
    _render_core_network("facebook")

    st.markdown("#### k-core 核心层结构")
    sizes = shared.read_csv("facebook_kcore_sizes.csv")
    fig = _core_layer_figure(
        sizes, "Facebook 全量 · 无向投影 k-core 层规模",
        "算法：networkx k-core（无向投影）｜范围：facebook 全量｜抽样比例：100%",
    )
    if fig is None:
        st.info("暂无结果")
    else:
        _plot_chart(fig)
    with st.expander("核心层明细（全部 core 层）", expanded=False):
        if sizes.empty:
            st.info("暂无结果")
        else:
            st.dataframe(sizes, width="stretch", hide_index=True)
    source = shared.source_line("facebook_components_summary.json", "facebook_kcore_summary.json", "facebook_kcore_sizes.csv")
    if source:
        st.caption(source)


def _render_livejournal():
    st.subheader("连接与核心结构")
    st.caption("口径区分：全量 LiveJournal 为有向关注网络；k-core 与 LPA 相关分析仅使用 livejournal_e1（1% 边抽样）的无向简单投影，两者数字不得混用。")

    full = shared.read_json("livejournal_components_summary.json") or {}
    full_base = shared.read_json("livejournal_summary.json") or {}
    e1 = shared.read_json("livejournal_e1_components_summary.json") or {}
    e1_kcore = shared.read_json("livejournal_e1_kcore_summary.json") or {}
    if not full or not e1:
        st.info("暂无结果")
        return

    st.markdown("##### 全量 LiveJournal（有向，4,847,571 节点 / 68,993,773 边）")
    full_weak = full.get("weak") or {}
    cols = st.columns(4)
    cols[0].metric("最大出度", shared.fmt_int(full_base.get("max_out_degree", 0)))
    cols[1].metric("最大入度", shared.fmt_int(full_base.get("max_in_degree", 0)))
    cols[2].metric("平均出度", shared.fmt_float(full_base.get("avg_out_degree"), 3))
    cols[3].metric("弱连通分量数", "%s（最大占 %s）" % (
        shared.fmt_int(full_weak.get("count", 0)), shared.fmt_pct(full_weak.get("biggest_ratio"), 2),
    ))
    st.caption(
        "全量弱连通：最大弱连通分量 %s 节点（%s），节点总数 %s；"
        "全量强连通未运行（跳过原因：%s），不能拿 1%% 抽样的强连通数字充当全量结论。"
        % (
            shared.fmt_int(full_weak.get("biggest", 0)),
            shared.fmt_pct(full_weak.get("biggest_ratio"), 2),
            shared.fmt_int(full.get("nodes", 0)),
            full.get("strong_skip_reason") or "未记录",
        )
    )

    st.markdown("##### livejournal_e1（1% 边抽样，无向投影）")
    st.caption(
        "抽样口径：1%% 边抽样（原始有向边 %s，无向简单投影 %s 边，删自环 %s）｜算法：Spark 连通分量 / networkx k-core"
        % (
            shared.fmt_int(e1.get("directed_edges", 0)),
            shared.fmt_int(e1.get("undirected_projection_edges", 0)),
            shared.fmt_int((e1.get("kcore") or {}).get("self_loops_removed", 0)),
        )
    )
    weak = e1.get("weak") or {}
    strong = e1.get("strong") or {}
    cols = st.columns(4)
    cols[0].metric("弱连通分量数", shared.fmt_int(weak.get("count", 0)))
    cols[1].metric("最大弱分量", "%s（%s）" % (
        shared.fmt_int(weak.get("biggest", 0)), shared.fmt_pct(weak.get("biggest_ratio"), 2),
    ))
    cols[2].metric("强连通分量数", shared.fmt_int(strong.get("count", 0)))
    cols[3].metric("最大强分量", "%s（%s）" % (
        shared.fmt_int(strong.get("biggest", 0)), shared.fmt_pct(strong.get("biggest_ratio"), 2),
    ))
    cols = st.columns(3)
    cols[0].metric("最大强分量 / 最大弱分量", shared.fmt_float(e1.get("strong_over_weak"), 4))
    cols[1].metric("最大 core", shared.fmt_int(e1_kcore.get("max_core", 0)))
    cols[2].metric("最大 core 节点数", "%s（%s）" % (
        shared.fmt_int(e1_kcore.get("max_core_nodes", 0)), shared.fmt_pct(e1_kcore.get("max_core_ratio"), 3),
    ))

    st.markdown("#### 核心结构网络")
    _render_core_network("livejournal")

    st.markdown("#### k-core 核心层结构（livejournal_e1，无向投影）")
    sizes = shared.read_csv("livejournal_e1_kcore_sizes.csv")
    fig = _core_layer_figure(
        sizes, "livejournal_e1（1% 边抽样）· 无向投影 k-core 层规模",
        "算法：networkx k-core（无向投影）｜范围：livejournal_e1，1% 边抽样｜仅适用于 1% 抽样",
    )
    if fig is None:
        st.info("暂无结果")
    else:
        _plot_chart(fig)
    with st.expander("核心层明细（全部 core 层）", expanded=False):
        if sizes.empty:
            st.info("暂无结果")
        else:
            st.dataframe(sizes, width="stretch", hide_index=True)
    source = shared.source_line(
        "livejournal_components_summary.json", "livejournal_summary.json",
        "livejournal_e1_components_summary.json", "livejournal_e1_kcore_summary.json",
        "livejournal_e1_kcore_sizes.csv",
    )
    if source:
        st.caption(source)


def render(dataset):
    """D 的公共导航调用入口：dataset ∈ {facebook, livejournal}。"""
    if dataset == "facebook":
        _render_facebook()
    elif dataset == "livejournal":
        _render_livejournal()
    else:
        st.info("暂无结果")
        st.caption("未知数据集：%s" % dataset)
