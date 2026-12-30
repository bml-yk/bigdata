# -*- coding: utf-8 -*-
"""B 页面：圈层与社区。

`render(dataset)` 由 D 的公共导航调用。
只读取正式结果文件与 A 生成的 `results/graph_views/`，不重算全局指标，
也不直接写 `results/graph_views/`。
"""
import pandas as pd
import streamlit as st

from . import _b_shared as shared


def _ensure_state():
    # 允许作为独立 Streamlit 页面或由 app.py 导入时都能运行
    if "st" not in globals():
        raise RuntimeError("streamlit 未加载")


def _plot_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def _render_network_section(dataset, manifest):
    if manifest is None:
        st.info("暂无结果")
        st.caption(
            "尚未找到 A 生成的图视图（results/graph_views/%s/manifest.json）。"
            "网络图由 A 的 build_graph_views.py 生产，本页不用统计表伪造网络。" % dataset
        )
        return

    entries = manifest.get("views") or []
    if not entries:
        st.info("暂无结果")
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
        st.info("暂无结果")
        st.caption("图视图文件缺失或格式不合法：%s" % entry.get("path", ""))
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
        format_func=lambda i: "%s（%s）" % (groupings[i].get("name", groupings[i].get("id")),
                                          "可重叠" if groupings[i].get("kind") == "overlapping" else "划分"),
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
        shared.fmt_int(len(view.get("nodes") or [])),
        shared.fmt_int(len(view.get("edges") or [])),
    )
    if selection:
        caption += "｜选择规则：%s" % selection
    if view_scope.get("visual_sample"):
        caption += "｜视觉抽样：是"
    st.caption(caption)
    if view.get("directed"):
        st.caption("该展示视图为有向图；连线仅表示相邻，方向口径以正式结果为准。")


def _render_facebook():
    st.subheader("圈层与社区")
    st.caption("口径：全量无向 Facebook 好友图（facebook_combined）与 10 个 ego 网络｜算法：Louvain（python-louvain）｜抽样比例：100%")

    community = shared.read_json("facebook_community_summary.json") or {}
    circles_summary = shared.read_json("facebook_circles_summary.json") or {}
    memberships = shared.read_json("facebook_circle_memberships_summary.json") or {}
    louvain_assign = shared.read_json("facebook_louvain_assignments_summary.json") or {}
    ego_assign = shared.read_json("facebook_ego_louvain_assignments_summary.json") or {}

    cols = st.columns(4)
    cols[0].metric("全图节点", shared.fmt_int(community.get("nodes", 0)))
    cols[1].metric("全图边", shared.fmt_int(community.get("edges", 0)))
    cols[2].metric("人工圈子总数", shared.fmt_int(memberships.get("total_circles", 0)))
    cols[3].metric("已标注节点比例", shared.fmt_pct(community.get("labelled_node_ratio"), 2))

    louvain = (community.get("louvain") or {})
    comm_stats = louvain.get("communities") or {}
    mod_stats = louvain.get("modularity") or {}
    cols = st.columns(4)
    cols[0].metric(
        "Louvain 社区数（10 种子）",
        "%s–%s" % (shared.fmt_int(comm_stats.get("min", 0)), shared.fmt_int(comm_stats.get("max", 0)))
        if comm_stats else "—",
    )
    cols[1].metric("平均模块度", shared.fmt_float(mod_stats.get("mean"), 4) if mod_stats else "—")
    cols[2].metric("ego 平均 NMI", shared.fmt_float(circles_summary.get("mean_nmi"), 4))
    cols[3].metric("ego 平均模块度", shared.fmt_float(circles_summary.get("mean_modularity"), 4))

    if memberships:
        st.caption(
            "节点级归属已落盘：人工圈子 %s 条（完整多归属，%s 个多归属节点）；"
            "全图 Louvain 归属覆盖 %s/%s 节点（seed=%s）；ego Louvain 归属覆盖 10 个 ego、每个节点恰好一次（seed=%s）。"
            % (
                shared.fmt_int(memberships.get("total_kept_memberships", 0)),
                shared.fmt_int(memberships.get("total_multi_membership_nodes", 0)),
                shared.fmt_int(louvain_assign.get("covered_nodes", 0)),
                shared.fmt_int(louvain_assign.get("nodes", 0)),
                louvain_assign.get("seed", "—"),
                ego_assign.get("seed", "—"),
            )
        )

    st.markdown("#### 社区着色网络")
    manifest = shared.load_manifest("facebook")
    _render_network_section("facebook", manifest)

    with st.expander("辅助指标：人工圈子与检测社区（表格 / 稳定性）", expanded=False):
        st.markdown("**每个 ego 网络的人工圈子还原度（NMI）**")
        nmi_df = shared.read_csv("facebook_circles_nmi.csv")
        if nmi_df.empty:
            st.info("暂无结果")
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
            st.info("暂无结果")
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
                        shared.fmt_int(pairwise.get("pairs", 0)),
                        shared.fmt_float(pairwise.get("min"), 4),
                        shared.fmt_float(pairwise.get("mean"), 4),
                        shared.fmt_float(pairwise.get("max"), 4),
                    )
                )

        st.markdown("**全图 Louvain 社区汇总（Top 10，按规模）**")
        comm_df = shared.read_csv("facebook_louvain_community_summary.csv")
        if comm_df.empty:
            st.info("暂无结果")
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

    source = shared.source_line(
        "facebook_community_summary.json", "facebook_circles_summary.json",
        "facebook_circle_memberships_summary.json", "facebook_louvain_assignments_summary.json",
        "facebook_ego_louvain_assignments_summary.json", "facebook_circles_nmi.csv",
    )
    if source:
        st.caption(source)


def _render_livejournal():
    st.subheader("圈层与社区")
    summary = shared.read_json("livejournal_e1_lpa_summary.json") or {}
    diagnostics = shared.read_json("livejournal_e1_lpa_diagnostics.json") or {}
    assignments = shared.read_json("livejournal_e1_lpa_assignments_summary.json") or {}
    st.caption(
        "口径：LiveJournal 1%% 边抽样（livejournal_e1，非全量）｜算法：GraphFrames LPA（max_iter=%s）｜"
        "输入：原始有向边 %s，LPA 无向简单投影 %s 边｜抽样比例：1%% 边抽样"
        % (
            summary.get("max_iter", "—"),
            shared.fmt_int(689865),
            shared.fmt_int(summary.get("edges", 0)),
        )
    )
    if not summary:
        st.info("暂无结果")
        return

    cols = st.columns(4)
    cols[0].metric("样本节点", shared.fmt_int(summary.get("nodes", 0)))
    cols[1].metric("LPA 社区数", shared.fmt_int(summary.get("communities", 0)))
    cols[2].metric("最大社区", "%s（%s）" % (
        shared.fmt_int(summary.get("largest_community", 0)),
        shared.fmt_pct(summary.get("largest_ratio"), 3),
    ))
    cols[3].metric("单节点社区比例", shared.fmt_pct(summary.get("singleton_community_ratio"), 2))

    cols = st.columns(3)
    cols[0].metric("平均社区大小", shared.fmt_float(summary.get("average_community_size"), 3))
    cols[1].metric("5 次两两 NMI", shared.fmt_float((summary.get("pairwise_nmi") or {}).get("min"), 3))
    cols[2].metric("确定性复现", "是" if diagnostics.get("stability_type") == "deterministic_repeat" else "—")

    st.caption(
        "说明：GraphFrames LPA 无随机种子参数；5 次独立运行结果一致仅表示固定初始化下的确定性复现，"
        "不能表述为随机稳定性。当前结果高度碎片化；全量 LiveJournal 的 LPA 未运行，不能外推。"
    )
    if assignments:
        st.caption(
            "节点级归属已落盘：覆盖 %s/%s 节点（%.0f%%），共 %s 个社区；"
            "跨社区有向边 %s 条（%s 个社区对），保留原始方向。"
            % (
                shared.fmt_int(assignments.get("covered_nodes", 0)),
                shared.fmt_int(assignments.get("nodes", 0)),
                100 * float(assignments.get("coverage", 0)),
                shared.fmt_int(assignments.get("communities", 0)),
                shared.fmt_int(assignments.get("cross_community_directed_edges", 0)),
                shared.fmt_int(assignments.get("inter_community_edge_pairs", 0)),
            )
        )

    st.markdown("#### 社区着色网络")
    manifest = shared.load_manifest("livejournal")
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
            st.info("暂无结果")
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
            st.info("暂无结果")
        else:
            cols_show = [c for c in (
                "rank", "source_group", "target_group", "weight",
            ) if c in top_edges.columns]
            st.dataframe(top_edges.head(15)[cols_show], width="stretch", hide_index=True)
        st.caption(
            "跨社区边基于原始有向边统计，保留 source→target 方向；"
            "完整跨社区边写入分析层 Parquet：data/parquet/livejournal_e1/ads/inter_community_edges/。"
        )

    source = shared.source_line(
        "livejournal_e1_lpa_summary.json", "livejournal_e1_lpa_diagnostics.json",
        "livejournal_e1_lpa_assignments_summary.json", "livejournal_e1_lpa_top_communities.csv",
        "livejournal_e1_lpa_top_inter_community_edges.csv",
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
