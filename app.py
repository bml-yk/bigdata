"""社交网络结构分析数字大屏。"""
import plotly.express as px
import streamlit as st

from src import dashboard_data as data


DATASET_NAMES = {"facebook": "Facebook", "livejournal": "LiveJournal"}
GRAPH_TYPES = {"undirected": "无向", "directed": "有向"}


def _show_empty():
    st.info("暂无结果")


def _integer(value):
    return "暂无结果" if value is None else f"{value:,}"


def _decimal(value):
    if value is None:
        return "暂无结果"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _percent(value):
    return "暂无结果" if value is None else f"{value:.2%}"


def _range_text(minimum, maximum, formatter):
    if minimum is None or maximum is None:
        return "暂无结果"
    if minimum == maximum:
        return formatter(minimum)
    return f"{formatter(minimum)} ~ {formatter(maximum)}"


def _style_figure(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbeafe"},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    fig.update_xaxes(gridcolor="#1e3a5f", zerolinecolor="#1e3a5f")
    fig.update_yaxes(gridcolor="#1e3a5f", zerolinecolor="#1e3a5f")
    return fig


def _render_overview(dataset):
    result = data.load_overview(dataset)
    if result is None:
        _show_empty()
        return

    summary = result["summary"]
    columns = st.columns(5)
    columns[0].metric("节点数", _integer(summary.get("nodes")))
    columns[1].metric("边数", _integer(summary.get("edges")))
    columns[2].metric(
        "图类型", GRAPH_TYPES.get(summary.get("graph_type"), "暂无结果")
    )
    columns[3].metric("最大度", _integer(summary.get("max_degree")))
    columns[4].metric("平均度", _decimal(summary.get("avg_degree")))
    st.success(f"最近处理状态：{result['status']}（{result['updated_at']}）")
    st.caption(f"数据来源：{result['source']}")


def _render_degree(dataset):
    summary_result = data.load_degree_summary(dataset)
    summary = summary_result["summary"]
    distribution_result = data.load_degree_distribution(dataset)
    distribution = distribution_result["frame"]
    top20 = data.load_top20(dataset)

    st.subheader("度分布摘要")
    if summary is None:
        _show_empty()
        st.caption(f"缺少 {summary_result['source']}，由 src/02_degree.py 生成")
    else:
        quantiles = summary.get("degree_quantiles") or {}
        columns = st.columns(5)
        columns[0].metric("最大度", _integer(summary.get("max_degree")))
        columns[1].metric("平均度", _decimal(summary.get("avg_degree")))
        columns[2].metric("P50", _decimal(quantiles.get("p50")))
        columns[3].metric("P90", _decimal(quantiles.get("p90")))
        columns[4].metric("P99", _decimal(quantiles.get("p99")))
        st.caption(f"分位数来源：{summary_result['source']}")

    st.subheader("度分布图")
    if distribution.empty:
        _show_empty()
        st.caption(f"缺少 {distribution_result['source']}")
    else:
        valid = distribution[
            (distribution["degree"] > 0) & (distribution["node_count"] > 0)
        ]
        if valid.empty:
            _show_empty()
        else:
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

    st.subheader("Top20 节点")
    if top20.empty:
        _show_empty()
    else:
        table = top20.head(20).copy()
        table.insert(0, "排名", range(1, len(table) + 1))
        table = table.rename(columns={"node_id": "节点 ID", "degree": "度数"})
        columns = [column for column in ["排名", "节点 ID", "度数"] if column in table]
        st.dataframe(table[columns], hide_index=True, width="stretch")


def _render_components(dataset):
    result = data.load_components_summary(dataset)
    if result is None:
        _show_empty()
        return

    weak = result.get("weak")
    if not weak:
        _show_empty()
        return

    columns = st.columns(3)
    columns[0].metric("分量数量", _integer(weak.get("count")))
    columns[1].metric("最大分量节点数", _integer(weak.get("biggest")))
    columns[2].metric("最大分量占比", _percent(weak.get("biggest_ratio")))

    scope = result.get("scope")
    scope_text = {"full": "全量", "sample": "抽样"}.get(scope, scope or "暂无结果")
    sample_frac = result.get("sample_frac")
    if scope == "sample" and sample_frac is not None:
        scope_text += f"（比例 {sample_frac:.2%}）"
    st.markdown(f"**统计范围：** {scope_text}")
    st.caption("连通性口径：弱连通，计算时忽略边方向。")


def _render_facebook_community(summary, details):
    if summary is None:
        _show_empty()
    else:
        columns = st.columns(4)
        columns[0].metric("平均 NMI", _decimal(summary.get("mean_nmi")))
        columns[1].metric("平均模块度", _decimal(summary.get("mean_modularity")))
        columns[2].metric("ego 网络数", _integer(summary.get("egos")))
        columns[3].metric("最大社区占比", _percent(summary.get("largest_ratio")))
        if summary.get("note"):
            st.caption(summary["note"])

    st.subheader("各 ego 网络 NMI")
    if details.empty:
        _show_empty()
        return

    chart_data = details.copy()
    chart_data["ego"] = chart_data["ego"].astype(str)
    fig = px.bar(
        chart_data,
        x="ego",
        y="nmi",
        title="Louvain 与人工圈子的 NMI",
        labels={"ego": "ego 节点", "nmi": "NMI"},
        color_discrete_sequence=["#38bdf8"],
    )
    st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
    table = details.rename(
        columns={
            "ego": "ego 节点",
            "nodes": "节点数",
            "edges": "边数",
            "circles": "人工圈子数",
            "labelled_nodes": "已标注节点数",
            "modularity": "模块度",
            "nmi": "NMI",
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")


def _render_livejournal_community(summary, details):
    if summary is None:
        _show_empty()
    else:
        columns = st.columns(4)
        columns[0].metric("独立运行次数", _integer(summary.get("repeat")))
        columns[1].metric("抽样节点数", _integer(summary.get("nodes")))
        columns[2].metric(
            "社区数范围",
            _range_text(
                summary.get("communities_min"),
                summary.get("communities_max"),
                _integer,
            ),
        )
        columns[3].metric("最大社区占比", _percent(summary.get("largest_ratio")))
        st.caption(f"稳定性说明：{summary.get('seed', '暂无结果')}")

    st.subheader("1% LPA 多次运行结果")
    if details.empty:
        _show_empty()
        return

    fig = px.line(
        details,
        x="run",
        y="communities",
        markers=True,
        title="多次独立运行的社区数量",
        labels={"run": "运行次序", "communities": "社区数量"},
        color_discrete_sequence=["#38bdf8"],
    )
    st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
    table = details.rename(
        columns={
            "run": "运行次序",
            "seed": "随机种子",
            "max_iter": "最大迭代次数",
            "nodes": "节点数",
            "communities": "社区数量",
            "largest_community": "最大社区节点数",
            "largest_ratio": "最大社区占比",
            "elapsed_seconds": "耗时（秒）",
        }
    )
    if "最大社区占比" in table:
        table["最大社区占比"] = table["最大社区占比"].map(lambda value: f"{value:.2%}")
    st.dataframe(table, hide_index=True, width="stretch")


def _render_community(dataset):
    result = data.load_community_results(dataset)
    if dataset == "facebook":
        _render_facebook_community(result["summary"], result["details"])
    else:
        _render_livejournal_community(result["summary"], result["details"])


def _render_scale(dataset):
    results = data.load_scale_results(dataset)
    if results.empty:
        _show_empty()
        return

    results = results.sort_values("frac")
    modes = "、".join(results["master"].dropna().astype(str).unique())
    st.markdown(f"**运行模式：** `{modes or '暂无结果'}`")

    left, right = st.columns(2)
    with left:
        fig = px.line(
            results,
            x="frac",
            y="seconds",
            markers=True,
            title="数据规模与耗时",
            labels={"frac": "抽样比例", "seconds": "耗时（秒）"},
            color_discrete_sequence=["#38bdf8"],
        )
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(_style_figure(fig), width="stretch", theme=None)
    with right:
        fig = px.line(
            results,
            x="frac",
            y="edges_per_sec",
            markers=True,
            title="数据规模与吞吐",
            labels={"frac": "抽样比例", "edges_per_sec": "吞吐（边/秒）"},
            color_discrete_sequence=["#2dd4bf"],
        )
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(_style_figure(fig), width="stretch", theme=None)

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
        table["比例"] = table["比例"].map(lambda value: f"{value:.0%}")
    st.dataframe(table, hide_index=True, width="stretch")


def main():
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
    )
    st.sidebar.caption("页面仅读取分析脚本生成的真实结果，不使用模拟数据。")

    tabs = st.tabs(["总览", "度分布与 Top10", "连通性", "社区检测", "规模性能"])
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
