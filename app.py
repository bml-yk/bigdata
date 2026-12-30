"""社交网络结构分析数字大屏。

所有数字均通过 src/dashboard_data.py 从 results/ 读取；
结果缺失时按侧栏“正式展示模式”隐藏模块或显示“暂无结果”，不使用模拟数据。
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from src import dashboard_data as data


DATASET_NAMES = {"facebook": "Facebook", "livejournal": "LiveJournal"}
GRAPH_TYPES = {
    "undirected": "无向",
    "directed": "有向",
    "undirected_projection": "无向简单投影",
}

# 由 main() 根据侧栏开关设置：正式模式下隐藏无结果模块
HIDE_EMPTY = True


def _empty(source=None):
    """无结果模块的统一展示。正式模式直接隐藏，调试模式显示占位。"""
    if HIDE_EMPTY:
        return
    st.info("暂无结果")
    if source:
        sources = source if isinstance(source, list) else [source]
        st.caption("缺少 " + "、".join(sources) + "，由对应分析脚本生成")


def _integer(value):
    if value is None:
        return "暂无结果"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{value:,}"


def _nmi(value):
    if value is None:
        return "暂无结果"
    return f"{float(value):.4f}"


def _decimal(value):
    if value is None:
        return "暂无结果"
    return f"{float(value):,.4f}".rstrip("0").rstrip(".")


def _percent(value):
    return "暂无结果" if value is None else f"{float(value):.2%}"


def _range_text(minimum, maximum, formatter):
    if minimum is None or maximum is None:
        return "暂无结果"
    if minimum == maximum:
        return formatter(minimum)
    return f"{formatter(minimum)} ~ {formatter(maximum)}"


def _scope_line(text):
    st.markdown(f"**统计范围：** {text}")


def _source_caption(sources, prefix="数据来源"):
    if not sources:
        return
    st.caption(f"{prefix}：" + "、".join(sources))


def _style_figure(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbeafe"},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        legend={"title": {"text": ""}},
    )
    fig.update_xaxes(gridcolor="#1e3a5f", zerolinecolor="#1e3a5f")
    fig.update_yaxes(gridcolor="#1e3a5f", zerolinecolor="#1e3a5f")
    return fig


def _render_overview(dataset):
    result = data.load_overview(dataset)
    if result is None:
        _empty(f"results/{dataset}_warehouse_summary.json")
        return

    warehouse = result["warehouse"]
    base = result["base"]
    graph_type = warehouse.get("graph_type")
    scope_payload = warehouse.get("scope") is not None and warehouse or base

    if graph_type == "directed":
        columns = st.columns(6)
        columns[0].metric("节点数", _integer(warehouse.get("nodes")))
        columns[1].metric("边数", _integer(warehouse.get("edges")))
        columns[2].metric("图类型", GRAPH_TYPES.get(graph_type, "暂无结果"))
        columns[3].metric(
            "最大出度",
            _integer(base.get("max_out_degree", warehouse.get("max_degree"))),
        )
        columns[4].metric(
            "最大入度",
            _integer(base.get("max_in_degree", warehouse.get("max_in_degree"))),
        )
        columns[5].metric(
            "平均出度",
            _decimal(base.get("avg_out_degree", warehouse.get("avg_degree"))),
        )
        _scope_line(
            data.scope_text(
                scope_payload.get("scope"),
                scope_payload.get("sample_frac"),
                scope_payload.get("sample_mode"),
            )
            + "（有向关注图）"
        )
    else:
        columns = st.columns(5)
        columns[0].metric("节点数", _integer(warehouse.get("nodes")))
        columns[1].metric("边数", _integer(warehouse.get("edges")))
        columns[2].metric(
            "图类型", GRAPH_TYPES.get(graph_type, "暂无结果")
        )
        columns[3].metric("最大度", _integer(warehouse.get("max_degree")))
        columns[4].metric("平均度", _decimal(warehouse.get("avg_degree")))
        _scope_line(
            data.scope_text(
                scope_payload.get("scope"),
                scope_payload.get("sample_frac"),
                scope_payload.get("sample_mode"),
            )
            + "（无向好友图，两个端点各计 1 度）"
        )

    st.success(f"最近处理状态：{result['status']}（{result['updated_at']}）")
    _source_caption(result["sources"])


def _render_facebook_degree(summary, distribution_result, top20):
    if summary is None:
        _empty("results/facebook_degree_summary.json")
    else:
        st.subheader("度分布摘要")
        _scope_line(
            data.scope_text(
                summary.get("scope"),
                summary.get("sample_frac"),
                summary.get("sample_mode"),
            )
        )
        quantiles = summary.get("degree_quantiles") or {}
        columns = st.columns(5)
        columns[0].metric("最大度", _integer(summary.get("max_degree")))
        columns[1].metric("平均度", _decimal(summary.get("avg_degree")))
        columns[2].metric("P50", _decimal(quantiles.get("p50")))
        columns[3].metric("P90", _decimal(quantiles.get("p90")))
        columns[4].metric("P99", _decimal(quantiles.get("p99")))
        st.caption("分位数来源：results/facebook_degree_summary.json")

    distribution = distribution_result["frame"]
    if distribution.empty:
        _empty(distribution_result["sources"])
    else:
        valid = distribution[
            (distribution["degree"] > 0) & (distribution["node_count"] > 0)
        ]
        if valid.empty:
            _empty(distribution_result["sources"])
        else:
            st.subheader("度分布图")
            fig = px.scatter(
                valid,
                x="degree",
                y="node_count",
                log_x=True,
                log_y=True,
                title="度分布（双对数坐标）",
                labels={"degree": "度", "node_count": "节点数"},
                color_discrete_sequence=["#38bdf8"],
            )
            fig.update_traces(marker={"size": 6, "opacity": 0.75})
            st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
            _source_caption(distribution_result["sources"])

    if top20.empty:
        _empty("results/facebook_top20.csv")
    else:
        st.subheader("Top20 节点")
        table = top20.head(20).copy()
        table.insert(0, "排名", range(1, len(table) + 1))
        table = table.rename(columns={"node_id": "节点 ID", "degree": "度数"})
        columns = [
            column
            for column in ["排名", "节点 ID", "度数"]
            if column in table
        ]
        st.dataframe(
            table[columns], hide_index=True, width="stretch", height=760
        )
        _source_caption(["results/facebook_top20.csv"])


def _render_livejournal_degree_summary(summary):
    if summary is None:
        _empty("results/livejournal_degree_summary.json")
        return

    st.subheader("度分布摘要（有向图，入度 / 出度分别统计）")
    _scope_line(
        data.scope_text(
            summary.get("scope"),
            summary.get("sample_frac"),
            summary.get("sample_mode"),
        )
        + "（含零度节点的全部顶点）"
    )
    columns = st.columns(4)
    columns[0].metric("最大出度", _integer(summary.get("max_out_degree")))
    columns[1].metric("最大入度", _integer(summary.get("max_in_degree")))
    columns[2].metric("平均出度", _decimal(summary.get("avg_out_degree")))
    columns[3].metric("平均入度", _decimal(summary.get("avg_in_degree")))

    quantile_rows = []
    for direction, field, label in (
        ("out", "out_degree_quantiles", "出度"),
        ("in", "in_degree_quantiles", "入度"),
    ):
        quantiles = summary.get(field) or {}
        quantile_rows.append(
            {
                "方向": label,
                "P50": quantiles.get("p50"),
                "P90": quantiles.get("p90"),
                "P99": quantiles.get("p99"),
                "P99.9": quantiles.get("p999"),
            }
        )
    st.dataframe(pd.DataFrame(quantile_rows), hide_index=True, width="stretch")

    out_head = summary.get("out_degree_head") or {}
    in_head = summary.get("in_degree_head") or {}
    head_columns = st.columns(2)
    head_columns[0].metric(
        "Top 0.1% 出度头部边占比",
        _percent(out_head.get("head_edge_share")),
    )
    head_columns[1].metric(
        "Top 0.1% 入度头部边占比",
        _percent(in_head.get("head_edge_share")),
    )
    st.caption(
        "头部节点数 %s（出度切入度 %s / 入度切入度 %s）；"
        "精确 Top-K 按度数降序、节点 ID 升序选取。"
        % (
            _integer(summary.get("head_node_count")),
            out_head.get("cutoff_degree", "暂无结果"),
            in_head.get("cutoff_degree", "暂无结果"),
        )
    )

    power_rows = []
    for field, label in (
        ("power_law_out", "出度幂律"),
        ("power_law_in", "入度幂律"),
    ):
        fit = summary.get(field) or {}
        if fit:
            power_rows.append(
                {
                    "拟合方向": label,
                    "alpha": _decimal(fit.get("alpha")),
                    "x_min": _integer(fit.get("x_min")),
                    "KS 距离": _decimal(fit.get("ks")),
                    "尾部节点占比": _percent(fit.get("tail_ratio")),
                }
            )
    if power_rows:
        st.markdown("**离散幂律拟合（仅正度数尾部）**")
        st.dataframe(pd.DataFrame(power_rows), hide_index=True, width="stretch")

    asymmetry = summary.get("in_out_asymmetry") or {}
    if asymmetry.get("conclusion"):
        st.caption("入度/出度对比：" + asymmetry["conclusion"])


def _render_livejournal_degree(summary, distribution_result, top20):
    _render_livejournal_degree_summary(summary)

    distribution = distribution_result["frame"]
    if distribution.empty:
        _empty(distribution_result["sources"])
    else:
        valid = distribution[
            (distribution["degree"] > 0) & (distribution["node_count"] > 0)
        ]
        if valid.empty:
            _empty(distribution_result["sources"])
        else:
            st.subheader("入度 / 出度分布图")
            fig = px.scatter(
                valid,
                x="degree",
                y="node_count",
                log_x=True,
                log_y=True,
                color="direction",
                title="入度与出度分布（双对数坐标）",
                labels={
                    "degree": "度",
                    "node_count": "节点数",
                    "direction": "方向",
                },
                color_discrete_map={"out": "#38bdf8", "in": "#f472b6"},
            )
            fig.update_traces(marker={"size": 6, "opacity": 0.7})
            st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
            _source_caption(distribution_result["sources"])

    top20 = data.load_top20("livejournal")
    if top20.empty:
        _empty("results/livejournal_top20.csv")
    else:
        st.subheader("Top20 出度节点（附对应入度）")
        table = top20.head(20).copy()
        table.insert(0, "排名", range(1, len(table) + 1))
        table = table.rename(
            columns={
                "node_id": "节点 ID",
                "out_degree": "出度",
                "in_degree": "入度",
            }
        )
        columns = [
            column
            for column in ["排名", "节点 ID", "出度", "入度"]
            if column in table
        ]
        st.dataframe(
            table[columns], hide_index=True, width="stretch", height=760
        )
        _source_caption(["results/livejournal_top20.csv"])


def _render_degree(dataset):
    summary_result = data.load_degree_summary(dataset)
    distribution_result = data.load_degree_distribution(dataset)
    if dataset == "facebook":
        _render_facebook_degree(
            summary_result["summary"],
            distribution_result,
            data.load_top20(dataset),
        )
    else:
        _render_livejournal_degree(
            summary_result["summary"],
            distribution_result,
            data.load_top20(dataset),
        )
    if summary_result["summary"] is not None:
        _source_caption(
            [summary_result["source"]],
            prefix="摘要来源",
        )


def _render_kcore_chart(sizes, source):
    if sizes is None or sizes.empty:
        _empty(source)
        return
    fig = px.bar(
        sizes,
        x="core",
        y="node_count",
        title="k-core 各层节点数",
        labels={"core": "核层级", "node_count": "节点数"},
        color_discrete_sequence=["#38bdf8"],
    )
    st.plotly_chart(_style_figure(fig, height=320), width="stretch", theme=None)
    _source_caption([source])


def _render_facebook_components(result):
    primary = result["primary"]
    weak = primary.get("weak") or {}
    _scope_line(
        data.scope_text(
            primary.get("scope"),
            primary.get("sample_frac"),
            primary.get("sample_mode"),
        )
        + "（无向图，弱连通等价于连通）"
    )
    columns = st.columns(3)
    columns[0].metric("分量数量", _integer(weak.get("count")))
    columns[1].metric("最大分量节点数", _integer(weak.get("biggest")))
    columns[2].metric("最大分量占比", _percent(weak.get("biggest_ratio")))
    if primary.get("strong_skip_reason"):
        st.caption("强连通：" + primary["strong_skip_reason"])

    kcore = primary.get("kcore") or {}
    if kcore:
        st.markdown("**k-core**")
        kcolumns = st.columns(3)
        kcolumns[0].metric("最大 k-core 层级", _integer(kcore.get("max_core")))
        kcolumns[1].metric(
            "最大核节点数", _integer(kcore.get("max_core_nodes"))
        )
        kcolumns[2].metric(
            "最大核节点占比", _percent(kcore.get("max_core_ratio"))
        )
        _render_kcore_chart(
            result.get("kcore_sizes"), result["kcore_sizes_source"]
        )
    _source_caption([result["primary_source"], result["kcore_sizes_source"]])


def _render_livejournal_components(result):
    primary = result.get("primary")
    if primary is None:
        _empty(result.get("primary_source"))
    else:
        weak = primary.get("weak") or {}
        st.markdown("**全量弱连通（有向图忽略边方向）**")
        _scope_line(
            data.scope_text(
                primary.get("scope"),
                primary.get("sample_frac"),
                primary.get("sample_mode"),
            )
        )
        columns = st.columns(3)
        columns[0].metric("弱连通分量数", _integer(weak.get("count")))
        columns[1].metric("最大弱分量节点数", _integer(weak.get("biggest")))
        columns[2].metric("最大弱分量占比", _percent(weak.get("biggest_ratio")))
        if primary.get("strong_skip_reason"):
            st.caption("强连通 / k-core：" + primary["strong_skip_reason"])
        _source_caption([result["primary_source"]])

    e1 = result.get("e1")
    if e1 is None:
        _empty(result.get("e1_source"))
        return

    st.divider()
    st.markdown("**1% 边抽样：弱连通、强连通与 k-core（livejournal_e1）**")
    _scope_line(
        data.scope_text(
            e1.get("scope"), e1.get("sample_frac"), e1.get("sample_mode")
        )
        + "；强连通按有向图计算，k-core 使用删除自环并去重后的无向简单投影"
        + f"（{_integer(e1.get('undirected_projection_edges'))} 条边）"
    )

    e1_weak = e1.get("weak") or {}
    e1_strong = e1.get("strong") or {}
    columns = st.columns(4)
    columns[0].metric("弱连通分量数", _integer(e1_weak.get("count")))
    columns[1].metric(
        "最大弱分量占比", _percent(e1_weak.get("biggest_ratio"))
    )
    columns[2].metric("强连通分量数", _integer(e1_strong.get("count")))
    columns[3].metric(
        "最大强分量占比", _percent(e1_strong.get("biggest_ratio"))
    )
    columns = st.columns(2)
    columns[0].metric(
        "最大强分量节点数", _integer(e1_strong.get("biggest"))
    )
    columns[1].metric(
        "最大强 / 弱分量比", _decimal(e1.get("strong_over_weak"))
    )

    e1_kcore = e1.get("kcore") or {}
    if e1_kcore:
        kcolumns = st.columns(3)
        kcolumns[0].metric(
            "最大 k-core 层级", _integer(e1_kcore.get("max_core"))
        )
        kcolumns[1].metric(
            "最大核节点数", _integer(e1_kcore.get("max_core_nodes"))
        )
        kcolumns[2].metric(
            "最大核节点占比", _percent(e1_kcore.get("max_core_ratio"))
        )
        _render_kcore_chart(
            result.get("e1_kcore_sizes"),
            result["e1_kcore_sizes_source"],
        )
    _source_caption(
        [result["e1_source"], result["e1_kcore_sizes_source"]]
    )


def _render_components(dataset):
    result = data.load_components(dataset)
    if result is None:
        _empty(f"results/{dataset}_components_summary.json")
        return
    if dataset == "facebook":
        _render_facebook_components(result)
    else:
        _render_livejournal_components(result)


def _render_facebook_community(payload):
    community = payload["community"]
    circles = payload["circles"]

    if community is None:
        if circles is None:
            _empty(payload["sources"])
            return
        columns = st.columns(4)
        columns[0].metric("平均 NMI", _decimal(circles.get("mean_nmi")))
        columns[1].metric(
            "平均模块度", _decimal(circles.get("mean_modularity"))
        )
        columns[2].metric("ego 网络数", _integer(circles.get("egos")))
        columns[3].metric(
            "最大社区占比",
            _percent((circles.get("ego_aggregate") or {}).get(
                "mean_largest_community_ratio"
            )),
        )
        if circles.get("note"):
            st.caption(circles["note"])
        _scope_line("全量")
    else:
        _scope_line(
            data.scope_text(
                community.get("scope"),
                community.get("sample_frac"),
            )
            + "（无向好友图；10 个 ego 网络人工圈子 + 全图 Louvain）"
        )
        louvain = community.get("louvain") or {}
        communities_range = louvain.get("communities") or {}
        modularity_range = louvain.get("modularity") or {}
        pairwise = louvain.get("pairwise_nmi") or {}
        columns = st.columns(5)
        columns[0].metric(
            "人工标注节点比例",
            _percent(community.get("labelled_node_ratio")),
        )
        columns[1].metric(
            "Louvain 社区数范围",
            _range_text(
                communities_range.get("min"),
                communities_range.get("max"),
                _integer,
            ),
        )
        columns[2].metric(
            "模块度均值", _decimal(modularity_range.get("mean"))
        )
        columns[3].metric(
            "最大社区占比（全图 Louvain）",
            _percent(community.get("largest_community_ratio")),
        )
        columns[4].metric(
            "种子两两 NMI 均值", _nmi(pairwise.get("mean"))
        )
        st.caption(
            "Louvain 随机种子 1–%s 共 %s 个；两两 NMI 范围 %s–%s（共 %s 对）。"
            % (
                louvain.get("seed_end", "暂无结果"),
                louvain.get("seed_count", "暂无结果"),
                _nmi(pairwise.get("min")),
                _nmi(pairwise.get("max")),
                pairwise.get("pairs", "暂无结果"),
            )
        )
        if community.get("note"):
            st.caption(community["note"])

    details = payload["circles_details"]
    if details.empty:
        _empty("results/facebook_circles_nmi.csv")
    else:
        st.subheader("各 ego 网络 NMI（Louvain 对人工圈子）")
        chart_data = details.copy()
        chart_data["ego"] = chart_data["ego"].astype(str)
        fig = px.bar(
            chart_data,
            x="ego",
            y="nmi",
            title="各 ego 网络的 NMI",
            labels={"ego": "ego 节点", "nmi": "NMI"},
            color_discrete_sequence=["#38bdf8"],
        )
        st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
        ego_columns = [
            "ego", "nodes", "edges", "circles", "labelled_nodes",
            "labelled_node_ratio", "modularity", "nmi",
            "largest_community", "largest_community_ratio",
            "average_community_size", "singleton_community_ratio",
        ]
        table = details[
            [column for column in ego_columns if column in details.columns]
        ].rename(
            columns={
                "ego": "ego 节点",
                "nodes": "节点数",
                "edges": "边数",
                "circles": "人工圈子数",
                "labelled_nodes": "已标注节点数",
                "labelled_node_ratio": "已标注比例",
                "modularity": "模块度",
                "nmi": "NMI",
                "largest_community": "最大社区节点数",
                "largest_community_ratio": "最大社区占比",
                "average_community_size": "平均社区大小",
                "singleton_community_ratio": "单节点社区比例",
            }
        )
        if "已标注比例" in table:
            table["已标注比例"] = table["已标注比例"].map(
                lambda value: f"{float(value):.2%}"
            )
        if "最大社区占比" in table:
            table["最大社区占比"] = table["最大社区占比"].map(
                lambda value: f"{float(value):.2%}"
            )
        st.dataframe(table, hide_index=True, width="stretch")

    stability = payload["stability"]
    if not stability.empty:
        st.subheader("全图 Louvain 随机种子稳定性（10 个种子）")
        left, right = st.columns(2)
        fig = px.line(
            stability,
            x="seed",
            y="communities",
            markers=True,
            title="不同种子的社区数量",
            labels={"seed": "随机种子", "communities": "社区数量"},
            color_discrete_sequence=["#38bdf8"],
        )
        left.plotly_chart(
            _style_figure(fig, height=340), width="stretch", theme=None
        )
        fig = px.line(
            stability,
            x="seed",
            y="modularity",
            markers=True,
            title="不同种子的模块度",
            labels={"seed": "随机种子", "modularity": "模块度"},
            color_discrete_sequence=["#2dd4bf"],
        )
        right.plotly_chart(
            _style_figure(fig, height=340), width="stretch", theme=None
        )
        table = stability.rename(
            columns={
                "seed": "随机种子",
                "nodes": "节点数",
                "communities": "社区数",
                "modularity": "模块度",
                "largest_community": "最大社区节点数",
                "largest_community_ratio": "最大社区占比",
                "average_community_size": "平均社区大小",
                "elapsed_seconds": "耗时（秒）",
            }
        )
        keep = [
            column
            for column in [
                "随机种子",
                "社区数",
                "模块度",
                "最大社区节点数",
                "最大社区占比",
                "平均社区大小",
                "耗时（秒）",
            ]
            if column in table
        ]
        if "最大社区占比" in table:
            table["最大社区占比"] = table["最大社区占比"].map(
                lambda value: f"{float(value):.2%}"
            )
        st.dataframe(table[keep], hide_index=True, width="stretch")
    else:
        _empty("results/facebook_louvain_stability.csv")

    _source_caption(payload["sources"])


def _render_livejournal_community(payload):
    summary = payload["summary"]
    diagnostics = payload.get("diagnostics") or {}
    if summary is None:
        _empty(payload["sources"])
        return

    _scope_line(
        data.scope_text(
            summary.get("scope"),
            summary.get("sample_frac"),
            summary.get("sample_mode")
            or ("edge" if summary.get("sample_frac") == 0.01 else None),
        )
        + "；"
        + GRAPH_TYPES.get(
            summary.get("graph_type"), summary.get("graph_type", "未知图类型")
        )
        + "（删除自环、去重后的无向简单投影）"
    )
    pairwise = summary.get("pairwise_nmi") or {}
    columns = st.columns(6)
    columns[0].metric("重复次数", _integer(summary.get("repeat")))
    columns[1].metric("参与节点数", _integer(summary.get("nodes")))
    columns[2].metric(
        "社区数",
        _range_text(
            summary.get("communities_min"),
            summary.get("communities_max"),
            _integer,
        ),
    )
    columns[3].metric(
        "最大社区占比", _percent(summary.get("largest_ratio"))
    )
    columns[4].metric(
        "单节点社区比例",
        _percent(summary.get("singleton_community_ratio")),
    )
    columns[5].metric("两两 NMI 均值", _nmi(pairwise.get("mean")))

    st.caption(
        "稳定性类型：%s；随机种子支持：%s；seed 字段：%s。"
        % (
            summary.get("stability_type", "暂无结果"),
            "是" if summary.get("random_seed_supported") else "否",
            summary.get("seed", "暂无结果"),
        )
    )
    if summary.get("note"):
        st.caption(summary["note"])
    if diagnostics.get("interpretation"):
        st.caption("诊断结论：" + diagnostics["interpretation"])

    details = payload["details"]
    if details.empty:
        _empty("results/livejournal_e1_lpa_stability.csv")
    else:
        st.subheader("1% LPA 多次运行结果")
        fig = px.line(
            details,
            x="run",
            y="communities",
            markers=True,
            title="各次运行的社区数量（确定性复现）",
            labels={"run": "运行次序", "communities": "社区数量"},
            color_discrete_sequence=["#38bdf8"],
        )
        st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
        table = details[
            [
                column
                for column in [
                    "run", "seed", "max_iter", "nodes", "edges",
                    "communities", "largest_community", "largest_ratio",
                    "average_community_size", "singleton_community_ratio",
                    "elapsed_seconds", "nmi_to_first_run",
                ]
                if column in details.columns
            ]
        ].rename(
            columns={
                "run": "运行次序",
                "seed": "随机种子",
                "max_iter": "最大迭代次数",
                "nodes": "节点数",
                "edges": "投影边数",
                "communities": "社区数量",
                "largest_community": "最大社区节点数",
                "largest_ratio": "最大社区占比",
                "average_community_size": "平均社区大小",
                "singleton_community_ratio": "单节点社区比例",
                "elapsed_seconds": "耗时（秒）",
                "nmi_to_first_run": "相对首次 NMI",
            }
        )
        if "最大社区占比" in table:
            table["最大社区占比"] = table["最大社区占比"].map(
                lambda value: f"{float(value):.4%}"
            )
        if "单节点社区比例" in table:
            table["单节点社区比例"] = table["单节点社区比例"].map(
                lambda value: f"{float(value):.2%}"
            )
        st.dataframe(table, hide_index=True, width="stretch")

    _source_caption(payload["sources"])


def _render_community(dataset):
    payload = data.load_community_results(dataset)
    if dataset == "facebook":
        _render_facebook_community(payload)
    else:
        _render_livejournal_community(payload)


def _render_scale_benchmark(dataset, frame, source):
    st.markdown("**历史对照：count + groupBy 基础作业规模曲线**")
    _scope_line(
        data.frac_range_text(frame) + "；运行模式 local[*]（单机多核）"
    )
    results = frame.sort_values("frac")
    left, right = st.columns(2)
    fig = px.line(
        results,
        x="frac",
        y="seconds",
        markers=True,
        title="抽样比例与作业耗时",
        labels={"frac": "抽样比例", "seconds": "耗时（秒）"},
        color_discrete_sequence=["#38bdf8"],
    )
    fig.update_xaxes(tickformat=".0%")
    left.plotly_chart(_style_figure(fig, height=340), width="stretch", theme=None)
    fig = px.line(
        results,
        x="frac",
        y="edges_per_sec",
        markers=True,
        title="抽样比例与吞吐",
        labels={"frac": "抽样比例", "edges_per_sec": "吞吐（边/秒）"},
        color_discrete_sequence=["#2dd4bf"],
    )
    fig.update_xaxes(tickformat=".0%")
    right.plotly_chart(_style_figure(fig, height=340), width="stretch", theme=None)

    table = results.rename(
        columns={
            "dataset": "数据集",
            "master": "运行模式",
            "frac": "比例",
            "edges": "边数",
            "seconds": "耗时（秒）",
            "edges_per_sec": "吞吐（边/秒）",
        }
    )
    if "比例" in table:
        table["比例"] = table["比例"].map(lambda value: f"{float(value):.0%}")
    st.dataframe(table, hide_index=True, width="stretch")
    _source_caption([source])


def _render_pagerank(summary_result):
    if summary_result is None:
        _empty("results/livejournal_pagerank_scale_summary.json")
        return
    summary = summary_result["summary"]
    if summary is None:
        _empty(summary_result["sources"])
        return

    parameters = summary.get("parameters") or {}
    machine = summary.get("machine") or {}
    st.subheader("PageRank 性能实验（GraphFrames，正式结果）")
    _scope_line(
        "5%–100% 物理哈希分片抽样（100% 为全量）；"
        "并行度对照固定 1% 负载；shuffle 调参固定 10% 负载"
    )
    st.caption(
        "固定参数：max_iter=%s、resetProbability=%s、每档重复 %s 次、"
        "driver 内存 %s、规模曲线 shuffle.partitions=%s；"
        "实际有效并行度 %s（逻辑 CPU %s）。%s"
        % (
            parameters.get("max_iter", "暂无结果"),
            parameters.get("reset_probability", "暂无结果"),
            parameters.get("repeats", "暂无结果"),
            parameters.get("driver_memory", "暂无结果"),
            parameters.get("scale_partitions", "暂无结果"),
            machine.get("local_star_effective_parallelism", "暂无结果"),
            machine.get("logical_cpus", "暂无结果"),
            machine.get("note", ""),
        )
    )

    scale = pd.DataFrame(summary.get("scale") or [])
    if not scale.empty:
        left, right = st.columns(2)
        fig = px.line(
            scale,
            x="frac",
            y="median_seconds",
            markers=True,
            title="规模 vs PageRank 中位耗时（3 次重复）",
            labels={
                "frac": "抽样比例",
                "median_seconds": "中位耗时（秒）",
            },
            color_discrete_sequence=["#38bdf8"],
        )
        fig.update_xaxes(tickformat=".0%")
        left.plotly_chart(
            _style_figure(fig, height=340), width="stretch", theme=None
        )
        fig = px.line(
            scale,
            x="frac",
            y="edges_per_sec",
            markers=True,
            title="规模 vs 吞吐",
            labels={"frac": "抽样比例", "edges_per_sec": "吞吐（边/秒）"},
            color_discrete_sequence=["#2dd4bf"],
        )
        fig.update_xaxes(tickformat=".0%")
        right.plotly_chart(
            _style_figure(fig, height=340), width="stretch", theme=None
        )
        table = scale[
            ["frac", "nodes", "edges", "median_seconds", "std_seconds",
             "iqr_seconds", "edges_per_sec"]
        ].copy()
        table["frac"] = table["frac"].map(lambda value: f"{float(value):.0%}")
        table.columns = [
            "比例", "节点数", "边数", "中位耗时（秒）",
            "标准差（秒）", "IQR（秒）", "吞吐（边/秒）",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    parallel = pd.DataFrame(summary.get("parallel") or [])
    if not parallel.empty:
        st.markdown("**并行度对照（1% 负载，shuffle.partitions=32）**")
        fig = px.bar(
            parallel,
            x="master",
            y="median_seconds",
            title="不同 master 的中位耗时",
            labels={"master": "Spark master", "median_seconds": "中位耗时（秒）"},
            color_discrete_sequence=["#38bdf8"],
        )
        st.plotly_chart(_style_figure(fig, height=320), width="stretch", theme=None)
        table = parallel[
            ["master", "parallelism", "median_seconds",
             "speedup_vs_local1", "parallel_efficiency"]
        ].copy()
        table.columns = [
            "运行模式", "实际并行度", "中位耗时（秒）",
            "相对 local[1] 加速比", "并行效率",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    shuffle = pd.DataFrame(summary.get("shuffle") or [])
    if not shuffle.empty:
        st.markdown("**shuffle.partitions 调参（10% 负载）**")
        fig = px.bar(
            shuffle,
            x="shuffle_partitions",
            y="median_seconds",
            title="shuffle 分区数 vs 中位耗时",
            labels={
                "shuffle_partitions": "shuffle.partitions",
                "median_seconds": "中位耗时（秒）",
            },
            color_discrete_sequence=["#f472b6"],
        )
        st.plotly_chart(_style_figure(fig, height=320), width="stretch", theme=None)
        table = shuffle[
            ["shuffle_partitions", "median_seconds", "std_seconds",
             "iqr_seconds", "edges_per_sec"]
        ].copy()
        table.columns = [
            "shuffle 分区数", "中位耗时（秒）", "标准差（秒）",
            "IQR（秒）", "吞吐（边/秒）",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    for conclusion in summary.get("conclusions") or []:
        st.caption("结论：" + conclusion)
    _source_caption(summary_result["sources"])


def _render_scale(dataset):
    frame, source = data.load_scale_results(dataset)
    if frame.empty:
        _empty(source)
    else:
        _render_scale_benchmark(dataset, frame, source)
    if dataset == "livejournal":
        pagerank_result = data.load_pagerank_results()
        if not frame.empty or pagerank_result.get("summary") is not None:
            st.divider()
        _render_pagerank(pagerank_result)


def main():
    global HIDE_EMPTY
    st.set_page_config(
        page_title="社交网络结构分析数字大屏",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top, #102a43 0, #07111f 48%, #050b14 100%);
        }
        [data-testid="stHeader"] {background: rgba(0,0,0,0);}
        [data-testid="stMetric"] {
            background: rgba(15, 35, 58, 0.88);
            border: 1px solid #1d4e6f;
            border-radius: 10px;
            padding: 14px 18px;
        }
        [data-testid="stMetricValue"] {color: #67e8f9;}
        [data-testid="stMetricLabel"] {color: #bfdbfe;}
        .stTabs [role="tablist"] {gap: 12px;}
        .stTabs [role="tab"] {
            background: rgba(15, 35, 58, 0.7);
            border-radius: 8px;
            padding-left: 20px;
            padding-right: 20px;
            color: #dbeafe !important;
        }
        .stTabs [role="tab"] * {color: #dbeafe !important;}
        .stTabs [aria-selected="true"],
        .stTabs [aria-selected="true"] * {color: #67e8f9 !important;}
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3 {
            color: #e0f2fe !important;
        }
        [data-testid="stMain"] .stMarkdown,
        [data-testid="stMain"] [data-testid="stCaptionContainer"] {
            color: #cbd5e1 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("社交网络结构分析数字大屏")
    st.caption("Facebook / LiveJournal · Spark 分析结果 · 数据来源 results/")

    st.sidebar.header("大屏控制")
    dataset = st.sidebar.selectbox(
        "数据集",
        options=list(DATASET_NAMES),
        format_func=lambda value: DATASET_NAMES[value],
        key="dataset",
    )
    HIDE_EMPTY = st.sidebar.checkbox(
        "正式展示模式（隐藏暂无结果模块）",
        value=True,
        help="开启后不渲染缺少结果的模块；关闭可查看缺失占位与来源文件。",
    )
    st.sidebar.caption("页面仅读取分析脚本生成的真实结果，不使用模拟数据。")

    tabs = st.tabs(
        ["总览", "度分布与 Top10", "连通性", "社区检测", "规模性能"]
    )
    with tabs[0]:
        _render_overview(dataset)
    with tabs[1]:
        _render_degree(dataset)
    with tabs[2]:
        _render_components(dataset)
    with tabs[3]:
        _render_community(dataset)
    with tabs[4]:
        _render_scale(dataset)


main()
