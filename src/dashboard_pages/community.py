# -*- coding: utf-8 -*-
"""B 页面：圈层与社区。

`render(dataset)` 由 D 的公共导航调用；格式化、空结果、来源与图表样式统一复用
`src/dashboard_ui.py`。只读取正式结果文件与 A 生成的图视图（graph_views 目录），
不重算全局指标，也不直接写 A 的图视图目录。
"""
import streamlit as st

from src import dashboard_ui as ui

from . import _b_shared as shared


def _plot_chart(fig):
    ui.render_plotly(fig)


def _render_network_section(dataset, manifest):
    if manifest is None:
        ui.empty_state(shared.graph_views_display(dataset, "manifest.json"))
        return

    entries = manifest.get("views") or []
    if not entries:
        ui.empty_state(shared.graph_views_display(dataset, "manifest.json"))
        return
    labels = [shared.view_label(entry) for entry in entries]
    preferred = shared.pick_default_view(manifest, preferred_ids=[
        "livejournal_community_meta", "community_meta", "meta_overview",
    ]) if dataset == "livejournal" else shared.pick_default_view(manifest, preferred_ids=["facebook_ego_698", "ego_698"])
    default_index = 0
    if preferred is not None and preferred in entries:
        default_index = entries.index(preferred)
    idx = st.selectbox(
        "展示视图（A 裁剪的展示视图，不等于全量）",
        options=list(range(len(entries))), index=default_index,
        format_func=lambda i: labels[i], key="b_community_view_%s" % dataset,
    )
    entry = entries[idx]
    view = shared.load_view(dataset, entry)
    if view is None:
        ui.empty_state(shared.graph_views_display(dataset, entry.get("path", "")))
        return

    groupings = view.get("groupings") or []
    if not groupings:
        st.caption("当前视图没有分组信息，无法着色。")
        return

    # 默认优先检测社区分组，其次才人工圈子；用户可切换
    default_grouping = 0
    for i, grouping in enumerate(groupings):
        text = (grouping.get("id", "") + " " + grouping.get("name", "")).lower()
        if any(token in text for token in ("louvain", "lpa", "community", "社区", "检测")):
            default_grouping = i
            break
    picked = st.selectbox(
        "着色方式",
        options=list(range(len(groupings))),
        index=default_grouping,
        format_func=lambda i: "%s（%s）" % (
            groupings[i].get("name", groupings[i].get("id")),
            "可重叠" if groupings[i].get("kind") == "overlapping" else "划分",
        ),
        key="b_community_grouping_%s" % dataset,
    )
    grouping = groupings[picked]
    fig = shared.build_grouping_figure(view, grouping_id=grouping.get("id"))
    if grouping.get("kind") == "overlapping":
        st.caption("人工圈子允许重叠：节点按首个圈子着色，悬停可查看完整圈子归属。")
    _plot_chart(fig)

    view_scope = view.get("scope") or entry.get("scope") or {}
    selection = view_scope.get("selection", "")
    caption = "展示视图：%s｜口径：%s｜视图内 %s 节点 / %s 边" % (
        entry.get("title", view.get("view_id", "")),
        shared.scope_label(dataset, view_scope),
        ui.format_integer(len(view.get("nodes") or [])),
        ui.format_integer(len(view.get("edges") or [])),
    )
    if selection:
        caption += "｜选择规则：%s" % selection
    if view_scope.get("visual_sample"):
        caption += "｜视觉抽样：是"
    st.caption(caption)
    if view.get("directed"):
        st.caption("该展示视图为有向图；连线仅表示相邻，方向口径以正式结果为准。")


def _render_facebook():
    community = shared.read_json("facebook_community_summary.json")
    if not community:
        if not ui.is_formal_mode():
            ui.page_heading("圈层与社区")
        ui.empty_state("results/facebook_community_summary.json")
        return

    ui.page_heading("圈层与社区")
    ui.scope_line("全量无向 Facebook 好友图（facebook_combined）与 10 个 ego 网络｜算法：Louvain（python-louvain）｜抽样比例：100%")

    circles_summary = shared.read_json("facebook_circles_summary.json") or {}
    memberships = shared.read_json("facebook_circle_memberships_summary.json") or {}
    louvain_assign = shared.read_json("facebook_louvain_assignments_summary.json") or {}
    ego_assign = shared.read_json("facebook_ego_louvain_assignments_summary.json") or {}

    cols = st.columns(4)
    cols[0].metric("全图节点", ui.format_integer(community.get("nodes")))
    cols[1].metric("全图边", ui.format_integer(community.get("edges")))
    cols[2].metric("人工圈子总数", ui.format_integer(memberships.get("total_circles")))
    cols[3].metric("已标注节点比例", ui.format_percent(community.get("labelled_node_ratio")))

    louvain = community.get("louvain") or {}
    comm_stats = louvain.get("communities") or {}
    mod_stats = louvain.get("modularity") or {}
    cols = st.columns(4)
    cols[0].metric(
        "Louvain 社区数（10 种子）",
        ui.format_range(comm_stats.get("min"), comm_stats.get("max"), ui.format_integer)
        if comm_stats else ui.MISSING_TEXT,
    )
    cols[1].metric("平均模块度", ui.format_decimal(mod_stats.get("mean")) if mod_stats else ui.MISSING_TEXT)
    cols[2].metric("ego 平均 NMI", ui.format_nmi(circles_summary.get("mean_nmi")))
    cols[3].metric("ego 平均模块度", ui.format_decimal(circles_summary.get("mean_modularity")))

    if memberships:
        with st.expander("查看数据口径与计算参数", expanded=False):
            st.caption(
                "节点级归属已落盘：人工圈子 %s 条（完整多归属，%s 个多归属节点）；"
                "全图 Louvain 归属覆盖 %s/%s 节点（seed=%s）；ego Louvain 归属覆盖 10 个 ego、每个节点恰好一次（seed=%s）。"
                % (
                    ui.format_integer(memberships.get("total_kept_memberships")),
                    ui.format_integer(memberships.get("total_multi_membership_nodes")),
                    ui.format_integer(louvain_assign.get("covered_nodes")),
                    ui.format_integer(louvain_assign.get("nodes")),
                    louvain_assign.get("seed", ui.MISSING_TEXT),
                    ego_assign.get("seed", ui.MISSING_TEXT),
                )
            )

    manifest = shared.load_manifest("facebook")
    if manifest is not None or not ui.is_formal_mode():
        st.markdown("#### 社区着色网络")
        _render_network_section("facebook", manifest)

    with st.expander("辅助指标：人工圈子与检测社区（表格 / 稳定性）", expanded=False):
        st.markdown("**每个 ego 网络的人工圈子还原度（NMI）**")
        nmi_df = shared.read_csv("facebook_circles_nmi.csv")
        if nmi_df.empty:
            ui.empty_state("results/facebook_circles_nmi.csv")
        else:
            show_cols = [c for c in (
                "ego", "nodes", "edges", "circles", "labelled_nodes", "labelled_node_ratio",
                "modularity", "nmi", "largest_community", "average_community_size",
            ) if c in nmi_df.columns]
            st.dataframe(nmi_df[show_cols], width="stretch", hide_index=True)
            st.caption(
                "NMI 使用“节点所属的第一个圈子”作为单标签评价，只用于衡量整体一致性；"
                "人工圈子允许重叠，完整多归属以分析层 circle_memberships 与网络图悬停数组为准。"
                "NMI 低也可能来自圈子重叠、未标注节点或划分粒度差异，不能直接写成“拓扑方法还原不了人工圈子”。"
            )

        st.markdown("**全图 Louvain 稳定性（10 个随机种子）**")
        stability = shared.read_csv("facebook_louvain_stability.csv")
        if stability.empty:
            ui.empty_state("results/facebook_louvain_stability.csv")
        else:
            keep = [c for c in (
                "seed", "communities", "modularity", "largest_community",
                "largest_community_ratio", "average_community_size", "elapsed_seconds",
            ) if c in stability.columns]
            st.dataframe(stability[keep], width="stretch", hide_index=True)
            pairwise = louvain.get("pairwise_nmi") or {}
            if pairwise:
                st.caption(
                    "10 个种子共 %s 组两两 NMI：最小 %s，平均 %s，最大 %s。"
                    % (
                        ui.format_integer(pairwise.get("pairs")),
                        ui.format_nmi(pairwise.get("min")),
                        ui.format_nmi(pairwise.get("mean")),
                        ui.format_nmi(pairwise.get("max")),
                    )
                )

        st.markdown("**全图 Louvain 社区汇总（Top 10，按规模）**")
        comm_df = shared.read_csv("facebook_louvain_community_summary.csv")
        if comm_df.empty:
            ui.empty_state("results/facebook_louvain_community_summary.csv")
        else:
            cols_show = [c for c in (
                "group_id", "community_size", "share_of_nodes", "internal_edges", "external_edges",
            ) if c in comm_df.columns]
            st.dataframe(comm_df.head(10)[cols_show], width="stretch", hide_index=True)
        edges_df = shared.read_csv("facebook_louvain_inter_community_edges.csv")
        if not edges_df.empty:
            st.markdown("**全图 Louvain 跨社区边（Top 10，无向社区对）**")
            cols_show = [c for c in ("source_group", "target_group", "weight") if c in edges_df.columns]
            st.dataframe(edges_df.head(10)[cols_show], width="stretch", hide_index=True)

    ui.source_caption(shared.existing_sources(
        "facebook_community_summary.json", "facebook_circles_summary.json",
        "facebook_circle_memberships_summary.json", "facebook_louvain_assignments_summary.json",
        "facebook_ego_louvain_assignments_summary.json", "facebook_circles_nmi.csv",
    ))


def _render_livejournal():
    summary = shared.read_json("livejournal_e1_lpa_summary.json")
    if not summary:
        if not ui.is_formal_mode():
            ui.page_heading("圈层与社区")
        ui.empty_state("results/livejournal_e1_lpa_summary.json")
        return

    ui.page_heading("圈层与社区")
    diagnostics = shared.read_json("livejournal_e1_lpa_diagnostics.json") or {}
    assignments = shared.read_json("livejournal_e1_lpa_assignments_summary.json") or {}
    ui.scope_line(
        "LiveJournal 1%% 边抽样（livejournal_e1，非全量）｜算法：GraphFrames LPA（max_iter=%s，shuffle_partitions=%s）｜"
        "输入：原始有向边 %s，LPA 无向简单投影 %s 边｜抽样比例：1%% 边抽样"
        % (
            summary.get("max_iter", ui.MISSING_TEXT),
            summary.get("shuffle_partitions", ui.MISSING_TEXT),
            ui.format_integer(689865),
            ui.format_integer(summary.get("edges")),
        )
    )

    cols = st.columns(4)
    cols[0].metric("样本节点", ui.format_integer(summary.get("nodes")))
    cols[1].metric("LPA 社区数", ui.format_integer(summary.get("communities")))
    cols[2].metric(
        "最大社区",
        ui.format_integer(summary.get("largest_community")),
        delta="占样本 %s" % ui.format_percent(summary.get("largest_ratio")),
    )
    cols[3].metric("单节点社区比例", ui.format_percent(summary.get("singleton_community_ratio")))

    cols = st.columns(3)
    cols[0].metric("平均社区大小", ui.format_decimal(summary.get("average_community_size")))
    cols[1].metric("%s 次两两 NMI" % summary.get("repeat", 5),
                   ui.format_nmi((summary.get("pairwise_nmi") or {}).get("min")))
    cols[2].metric("确定性复现（同配置）" if diagnostics.get("stability_type") == "deterministic_repeat" else "确定性复现",
                   "是" if diagnostics.get("stability_type") == "deterministic_repeat" else ui.MISSING_TEXT)

    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "说明：GraphFrames LPA 无随机种子参数；%s 次独立运行结果一致仅表示固定初始标签、同一 Spark 配置"
            "（shuffle_partitions=%s）下的确定性复现，改变分区数可能得到不同社区数，不能表述为跨配置或随机稳定性。"
            "当前结果高度碎片化；全量 LiveJournal 的 LPA 未运行，不能外推。"
            % (
                summary.get("repeat", 5),
                summary.get("shuffle_partitions", diagnostics.get("shuffle_partitions", ui.MISSING_TEXT)),
            )
        )
        if assignments:
            st.caption(
                "节点级归属已落盘：覆盖 %s/%s 节点（%s），共 %s 个社区；"
                "跨社区有向边 %s 条（%s 个社区对），保留原始方向。"
                % (
                    ui.format_integer(assignments.get("covered_nodes")),
                    ui.format_integer(assignments.get("nodes")),
                    ui.format_percent(assignments.get("coverage")),
                    ui.format_integer(assignments.get("communities")),
                    ui.format_integer(assignments.get("cross_community_directed_edges")),
                    ui.format_integer(assignments.get("inter_community_edge_pairs")),
                )
            )

    manifest = shared.load_manifest("livejournal")
    if manifest is not None or not ui.is_formal_mode():
        st.markdown("#### 社区着色网络")
        _render_network_section("livejournal", manifest)
    if manifest is not None:
        st.caption(
            "1% 抽样检测出几十万个碎片化社区，元网络只展示 A 选出的重点社区与其他社区；"
            "节点/边的选择规则写在上方视图说明中，页面不把全部社区画成一张图。"
        )

    with st.expander("辅助指标：重点社区与跨社区边（Top 15）", expanded=False):
        st.markdown("**规模最大的重点社区（Top 15）**")
        top_comm = shared.read_csv("livejournal_e1_lpa_top_communities.csv")
        if top_comm.empty:
            ui.empty_state("results/livejournal_e1_lpa_top_communities.csv")
        else:
            cols_show = [c for c in (
                "rank", "group_id", "community_size", "share_of_nodes",
                "internal_edges", "out_edges", "in_edges", "external_edges",
            ) if c in top_comm.columns]
            st.dataframe(top_comm.head(15)[cols_show], width="stretch", hide_index=True)
        st.caption("完整社区汇总写入分析层 Parquet：data/parquet/livejournal_e1/ads/community_summary/。")

        st.markdown("**权重最大的跨社区有向边（Top 15）**")
        top_edges = shared.read_csv("livejournal_e1_lpa_top_inter_community_edges.csv")
        if top_edges.empty:
            ui.empty_state("results/livejournal_e1_lpa_top_inter_community_edges.csv")
        else:
            cols_show = [c for c in (
                "rank", "source_group", "target_group", "weight",
            ) if c in top_edges.columns]
            st.dataframe(top_edges.head(15)[cols_show], width="stretch", hide_index=True)
        st.caption(
            "跨社区边基于原始有向边统计，保留 source→target 方向；"
            "完整跨社区边写入分析层 Parquet：data/parquet/livejournal_e1/ads/inter_community_edges/。"
        )

    ui.source_caption(shared.existing_sources(
        "livejournal_e1_lpa_summary.json", "livejournal_e1_lpa_diagnostics.json",
        "livejournal_e1_lpa_assignments_summary.json", "livejournal_e1_lpa_top_communities.csv",
        "livejournal_e1_lpa_top_inter_community_edges.csv",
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
