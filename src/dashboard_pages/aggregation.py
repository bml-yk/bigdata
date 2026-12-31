# -*- coding: utf-8 -*-
"""B 页面：社交关系聚集特征。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_ui as ui


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TAG_BY_DATASET = {"facebook": "facebook", "livejournal": "livejournal_e1"}
FILE_PREFIX = {"facebook": "facebook", "livejournal": "livejournal_e1"}


def load_summary(dataset):
    tag = TAG_BY_DATASET.get(dataset)
    if tag is None:
        return None
    path = RESULTS_DIR / "aggregation" / f"{tag}_summary.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("module") != "aggregation"
        or payload.get("dataset") != dataset
        or payload.get("tag") != tag
        or not isinstance(payload.get("result"), dict)
        or not isinstance(payload["result"].get("metrics"), dict)
    ):
        return None
    return {
        **payload,
        "_source": f"results/aggregation/{tag}_summary.json",
    }


def _read_csv(filename):
    path = RESULTS_DIR / "aggregation" / filename
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def _plot_chart(fig):
    ui.render_plotly(fig)


def _metric_value(metric):
    if not isinstance(metric, dict) or metric.get("status") == "not_applicable":
        return None
    return metric.get("value")


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) and abs(number) != float("inf") else None


def build_clustering_figure(frame):
    if frame.empty or "degree" not in frame:
        return None
    required = {"degree", "node_count", "mean_local_clustering"}
    if not required.issubset(frame.columns):
        return None
    values = []
    for row in frame.itertuples(index=False):
        degree = _number(getattr(row, "degree"))
        clustering = _number(getattr(row, "mean_local_clustering"))
        node_count = _number(getattr(row, "node_count"))
        if degree is None or clustering is None:
            continue
        values.append((degree, clustering, node_count or 0))
    if not values:
        return None
    xs, ys, sizes, text = [], [], [], []
    for degree, clustering, node_count in values:
        xs.append(degree)
        ys.append(clustering)
        sizes.append(max(7.0, min(25.0, 5.0 + 2.0 * (node_count ** 0.25))))
        text.append(
            "度数 %g<br>节点数 %s<br>平均局部聚类 %.4f"
            % (degree, ui.format_integer(node_count), clustering)
        )
    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            text=text,
            hoverinfo="text",
            line={"color": "#4e79a7", "width": 2},
            marker={
                "size": sizes,
                "color": ys,
                "colorscale": "Tealgrn",
                "showscale": True,
                "colorbar": {"title": "平均聚类"},
                "line": {"width": 0.7, "color": "rgba(255,255,255,0.75)"},
            },
        )
    )
    fig.update_layout(
        title="不同度数的平均局部聚类系数",
        xaxis={
            "title": "节点度数（无向投影）",
            "type": "log" if min(xs) > 0 else "linear",
        },
        yaxis={"title": "平均局部聚类系数", "range": [0, 1.02]},
        showlegend=False,
    )
    return ui.style_figure(fig, height=360)


def build_community_density_figure(frame, limit=10):
    if frame.empty:
        return None
    required = {"community_id", "node_count", "undirected_density"}
    if not required.issubset(frame.columns):
        return None
    frame = frame.sort_values(
        ["node_count", "community_id"], ascending=[False, True]
    ).head(limit)
    labels = frame["community_id"].astype(str).tolist()
    densities = [_number(value) or 0.0 for value in frame["undirected_density"]]
    counts = [_number(value) or 0 for value in frame["node_count"]]
    fig = go.Figure(
        go.Bar(
            x=densities,
            y=labels,
            orientation="h",
            marker={
                "color": densities,
                "colorscale": [
                    [0.0, "#BFDBFE"],
                    [0.55, "#60A5FA"],
                    [1.0, "#2563EB"],
                ],
                "showscale": False,
            },
            text=["%.4f" % value for value in densities],
            textposition="outside",
            cliponaxis=False,
            customdata=counts,
            hovertemplate=(
                "社区 %{y}<br>无向密度 %{x:.6f}<br>节点数 %{customdata:,}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="规模最大的 Top %d 社区内部连接密度" % len(labels),
        xaxis={"title": "社区内部连接密度", "range": [0, 1.14]},
        yaxis={
            "title": "社区 ID",
            "type": "category",
            "autorange": "reversed",
        },
        showlegend=False,
    )
    return ui.style_figure(fig, height=380)


def build_path_figure(frame):
    if frame.empty:
        return None
    required = {"source_id", "reachable_fraction", "mean_finite_distance"}
    if not required.issubset(frame.columns):
        return None
    labels = frame["source_id"].astype(str).tolist()
    fractions = [_number(value) or 0.0 for value in frame["reachable_fraction"]]
    distances = [_number(value) for value in frame["mean_finite_distance"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=fractions,
            name="可达节点比例",
            marker_color="#4e79a7",
            hovertemplate="地标 %{x}<br>可达比例 %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=distances,
            yaxis="y2",
            name="有限路径平均长度",
            mode="markers+lines",
            line={"color": "#f28e2b", "width": 2},
            marker={"size": 8},
            connectgaps=False,
            hovertemplate="地标 %{x}<br>平均距离 %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="固定种子地标 BFS：可达比例与有限路径平均长度",
        xaxis={"title": "地标 source_id", "type": "category"},
        yaxis={"title": "可达节点比例", "range": [0, 1.02]},
        yaxis2={
            "title": "有限路径平均长度",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
        },
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    return ui.style_figure(fig, height=390)


def _metric_summary_rows(metrics):
    rows = []
    for key, label in (
        ("triangles", "三角形数量"),
        ("clustering", "聚类系数"),
        ("degree_assortativity", "度数同配性"),
        ("reciprocity", "互惠率"),
        ("community_connections", "社区密度与跨社区比例"),
        ("shortest_paths", "抽样最短路径"),
    ):
        metric = metrics.get(key)
        if not isinstance(metric, dict):
            continue
        rows.append({
            "指标": label,
            "状态": metric.get("status"),
            "统计范围": metric.get("scope"),
            "公式": metric.get("formula"),
            "解释": metric.get("explanation"),
            "社交网络含义": metric.get("social_meaning"),
            "方法": metric.get("method"),
        })
    return pd.DataFrame(rows)


def render(dataset):
    if dataset not in ui.DATASET_NAMES:
        raise ValueError("不支持的数据集：%s" % dataset)
    result = load_summary(dataset)
    if result is None:
        if not ui.is_formal_mode():
            ui.page_heading("社交关系聚集特征")
        ui.empty_state(
            "results/aggregation/%s_summary.json"
            % TAG_BY_DATASET[dataset]
        )
        return

    tag = TAG_BY_DATASET[dataset]
    prefix = FILE_PREFIX[dataset]
    metrics = result["result"]["metrics"]
    triangles = _metric_value(metrics.get("triangles")) or {}
    clustering = _metric_value(metrics.get("clustering")) or {}
    assortativity = _metric_value(metrics.get("degree_assortativity")) or {}
    reciprocity_metric = metrics.get("reciprocity") or {}
    reciprocity = _metric_value(reciprocity_metric) or {}
    community = _metric_value(metrics.get("community_connections")) or {}
    paths = _metric_value(metrics.get("shortest_paths")) or {}

    ui.page_heading("社交关系聚集特征")
    ui.scope_line(
        result["input"].get("graph_scope_label")
        or result.get("scope", {}).get("graph_type")
    )
    if dataset == "facebook":
        st.caption(
            "Facebook 为全量无向好友图：三角形、聚类、同配、社区连接和固定地标路径均基于当前完整输入。"
        )
    else:
        st.caption(
            "LiveJournal 仅使用 livejournal_e1 的 1% 边抽样。三角形与聚类是该样本无向投影内精确值，"
            "不是全图估计；互惠率与同配性基于有向边，所有结论不得外推到 LiveJournal 全图。"
        )

    top = st.columns(4)
    top[0].metric("输入节点", ui.format_integer(result["input"].get("nodes")))
    top[1].metric(
        "无向投影边",
        ui.format_integer(result["input"].get("projection_edges")),
    )
    top[2].metric(
        "三角形数量",
        ui.format_integer(triangles.get("triangle_count")),
    )
    top[3].metric(
        "平均局部聚类",
        ui.format_decimal(clustering.get("average_local_clustering")),
    )

    second = st.columns(4)
    second[0].metric(
        "度数同配性",
        ui.format_decimal(assortativity.get("value")),
    )
    second[1].metric(
        "有向互惠率",
        (
            "不适用"
            if reciprocity_metric.get("status") == "not_applicable"
            else ui.format_percent(reciprocity.get("rate"))
        ),
        delta_color="off",
    )
    if reciprocity_metric.get("status") == "not_applicable":
        st.caption("有向互惠率不适用：Facebook 为无向图，没有方向。")
    second[2].metric(
        "跨社区比例",
        ui.format_percent(
            community.get(
                "directed_cross_community_share"
                if dataset == "livejournal"
                else "undirected_cross_community_share"
            )
        ),
    )
    second[3].metric(
        "地标平均可达比例",
        ui.format_percent(paths.get("mean_reachable_fraction")),
    )

    node_source = result["result"].get("community_source") or {}
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "口径：%s" % ", ".join(
                "%s=%s" % item
                for item in result.get("scope", {}).items()
                if item[0] in {
                    "graph_scope",
                    "graph_type",
                    "sample_frac",
                    "sample_mode",
                }
            )
        )
        st.caption(
            "社区口径：%s（来源：%s）｜路径地标：%s 个，种子 %s，来源 %s"
            % (
                node_source.get("algorithm", "未标注"),
                node_source.get("source", "未标注"),
                ui.format_integer(paths.get("landmarks")),
                paths.get("landmark_seed", "未标注"),
                paths.get("source_component", "未标注"),
            )
        )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        degree_frame = _read_csv(f"{prefix}_clustering_by_degree.csv")
        figure = build_clustering_figure(degree_frame)
        if figure is None:
            ui.empty_state(
                f"results/aggregation/{prefix}_clustering_by_degree.csv"
            )
        else:
            _plot_chart(figure)
            st.caption(
                "节点按无向投影度数分组；每个点是该度数区间的平均局部聚类系数。"
                "局部聚类高只说明邻居更容易彼此相连，不表示社区一定稳定。"
            )
    with right:
        community_frame = _read_csv(f"{prefix}_community_density.csv")
        figure = build_community_density_figure(community_frame)
        if figure is None:
            ui.empty_state(
                f"results/aggregation/{prefix}_community_density.csv"
            )
        else:
            _plot_chart(figure)
            st.caption(
                "只展示节点规模最大的 Top 10 社区；柱上数字为社区节点数。"
                "无向密度分母为 n(n-1)/2；LiveJournal 的有向密度与跨社区比例见汇总和明细表。"
            )

    path_frame = _read_csv(f"{prefix}_path_samples.csv")
    path_figure = build_path_figure(path_frame)
    if path_figure is not None:
        _plot_chart(path_figure)
        st.caption(
            "地标只从最大%s中固定抽样；不可达节点不进入有限路径平均值，"
            "图同时给出可达比例，避免把断图距离误读成短路径。"
            % paths.get("source_component", "连通分量")
        )
    else:
        ui.empty_state(f"results/aggregation/{prefix}_path_samples.csv")

    with st.expander("社区密度与跨社区边明细", expanded=False):
        if not community_frame.empty:
            st.dataframe(
                community_frame,
                hide_index=True,
                width="stretch",
                height=330,
            )
        else:
            ui.empty_state(
                f"results/aggregation/{prefix}_community_density.csv"
            )
        if dataset == "livejournal":
            st.caption(
                "社区标签来自 GraphFrames LPA（1% 边抽样无向投影）；"
                "跨社区比例同时保存有向边和无向投影两种口径，页面主指标使用有向边；"
                "边分母采用删除 5,206 条自环后的公共清理边表（684,659 条有向边）。"
            )
        cross_frame = _read_csv(f"{prefix}_cross_community_edges.csv")
        if not cross_frame.empty:
            st.dataframe(
                cross_frame.head(20),
                hide_index=True,
                width="stretch",
                height=260,
            )

    st.markdown("#### 每个指标的定义、范围与社交含义")
    st.dataframe(
        _metric_summary_rows(metrics),
        hide_index=True,
        width="stretch",
        height=520,
    )

    explanation = metrics.get("reciprocity", {})
    if dataset == "livejournal":
        st.info(
            "**互惠率口径：** %s。当前分子为 %s 条存在反向边的有序边，"
            "分母为 %s 条去重有向边；另给出无序节点对口径。"
            % (
                explanation.get("formula"),
                ui.format_integer(reciprocity.get("reciprocal_ordered_edges")),
                ui.format_integer(reciprocity.get("directed_edges")),
            )
        )
    else:
        st.info(
            "Facebook 是无向好友图，互惠率不适用。"
            "度数是直接好友数量；聚类系数衡量好友之间彼此相连的程度；"
            "两者表达的结构含义不同。"
        )

    sources = [
        result["_source"],
        *[
            path
            for path in (result["result"].get("files") or {}).values()
            if str(path).startswith("results/")
        ],
    ]
    ui.source_caption(sources)
