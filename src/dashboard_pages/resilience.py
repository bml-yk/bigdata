# -*- coding: utf-8 -*-
"""模块 2：关键节点与网络韧性页面（E）。

页面只读取 results/resilience/ 下本模块生成的正式实验结果；
删除前后网络图来自离线生成的裁剪视图 JSON（同一坐标），
不在浏览器内重算全图指标。手动删除模式与策略实验严格分开。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_ui as ui

# 注意：networkx/pyarrow 等重依赖只在手动模式中懒加载，避免拖慢公共大屏首屏。
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESILIENCE_DIR = PROJECT_ROOT / "results" / "resilience"
VIEW_RANDOM_SEED = 20261230

# 全局侧栏选择 livejournal 时，韧性实验的正式 tag 是 livejournal_e1
TAG_BY_DATASET = {"facebook": "facebook", "livejournal": "livejournal_e1"}
SCOPE_TEXT = {
    "facebook": "Facebook 全量无向好友图上的连通性实验",
    "livejournal_e1": (
        "LiveJournal 有向关注关系的无向投影；1% 边抽样（livejournal_e1），"
        "结论不得外推到全量"
    ),
}

STRATEGY_LABELS = {
    "degree": "最高度数",
    "pagerank": "最高 PageRank",
    "bridge": "社区桥接节点",
    "random": "随机删除（3 个固定种子）",
    "baseline": "0% 基线",
}


def _load_summary(tag: str):
    path = RESILIENCE_DIR / ("%s_summary.json" % tag)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_experiments(tag: str) -> pd.DataFrame:
    path = RESILIENCE_DIR / ("%s_experiments.csv" % tag)
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _load_view(tag: str, strategy: str, fraction: float, seed) -> dict | None:
    frac_text = ("%g" % fraction).replace(".", "p")
    if strategy == "random":
        filename = "random_%s_seed%s.json" % (frac_text, int(seed))
    else:
        filename = "%s_%s.json" % (strategy, frac_text)
    path = RESILIENCE_DIR / tag / "views" / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def _network_figure(view: dict, title: str, mode: str) -> go.Figure:
    """mode='before'：预览将删节点（红）与关联边；mode='after'：只画存活节点/边。"""
    positions = {node["id"]: (node["x"], node["y"]) for node in view["nodes"]}
    removed = {node["id"] for node in view["nodes"] if node.get("removed")}

    kept_x, kept_y, rem_x, rem_y = [], [], [], []
    edge_x, edge_y, removed_edge_x, removed_edge_y = [], [], [], []
    for edge in view["edges"]:
        source, target = edge["source"], edge["target"]
        if source not in positions or target not in positions:
            continue
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        if mode == "after" and edge.get("removed_edge"):
            continue
        if edge.get("removed_edge"):
            removed_edge_x.extend([x1, x2, None])
            removed_edge_y.extend([y1, y2, None])
        else:
            edge_x.extend([x1, x2, None])
            edge_y.extend([y1, y2, None])

    for node in view["nodes"]:
        x, y = node["x"], node["y"]
        if node["id"] in removed:
            if mode == "before":
                rem_x.append(x)
                rem_y.append(y)
        else:
            kept_x.append(x)
            kept_y.append(y)

    figure = go.Figure()
    if edge_x:
        figure.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(color="rgba(148,163,184,0.55)", width=1.1),
            hoverinfo="skip", showlegend=False,
        ))
    if removed_edge_x:
        figure.add_trace(go.Scatter(
            x=removed_edge_x, y=removed_edge_y, mode="lines",
            line=dict(color="rgba(248,113,113,0.85)", width=1.6),
            hoverinfo="skip", showlegend=False,
        ))
    figure.add_trace(go.Scatter(
        x=kept_x, y=kept_y, mode="markers", name="保留节点",
        marker=dict(size=7, color="#38bdf8", line=dict(width=0.5, color="#0b1220")),
        hovertemplate="保留节点 %{customdata}<extra></extra>",
        customdata=[node["id"] for node in view["nodes"] if node["id"] not in removed],
    ))
    if rem_x:
        figure.add_trace(go.Scatter(
            x=rem_x, y=rem_y, mode="markers", name="删除节点（删除前预览）",
            marker=dict(size=10, color="#f87171", line=dict(width=1, color="#fecaca")),
            hovertemplate="删除节点 %{customdata}<extra></extra>",
            customdata=[node["id"] for node in view["nodes"] if node["id"] in removed],
        ))
    figure.update_layout(
        title=title,
        height=560,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.02),
        hoverlabel=dict(font_size=12),
    )
    figure.update_xaxes(visible=False, showgrid=False, zeroline=False)
    figure.update_yaxes(visible=False, showgrid=False, scaleanchor="y")
    # 固定坐标范围，删除后不因自适应缩放改变视觉位置
    all_x = [node["x"] for node in view["nodes"]]
    all_y = [node["y"] for node in view["nodes"]]
    pad_x = (max(all_x) - min(all_x)) * 0.04 + 1e-6
    pad_y = (max(all_y) - min(all_y)) * 0.04 + 1e-6
    figure.update_xaxes(range=[min(all_x) - pad_x, max(all_x) + pad_x])
    figure.update_yaxes(range=[min(all_y) - pad_y, max(all_y) + pad_y])
    ui.style_figure(figure, height=560)
    figure.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return figure


def _strategy_curves(experiments: pd.DataFrame) -> pd.DataFrame:
    """随机策略按 3 个种子取均值；其余策略只有一行。"""
    nonzero = experiments[experiments["fraction"] > 0].copy()
    grouped = (
        nonzero.groupby(["strategy", "fraction"], as_index=False)
        .agg(
            largest_cc_ratio=("largest_cc_ratio", "mean"),
            reachable_pair_ratio=("reachable_pair_ratio", "mean"),
            community_split_ratio=("community_split_ratio", "mean"),
            removed_count=("removed_count", "first"),
        )
    )
    return grouped


def _render_curves(experiments: pd.DataFrame) -> None:
    grouped = _strategy_curves(experiments)
    if grouped.empty:
        return
    color_map = {
        "degree": "#38bdf8",
        "pagerank": "#2dd4bf",
        "bridge": "#f472b6",
        "random": "#fbbf24",
    }
    left, right = st.columns(2)
    fig = go.Figure()
    for strategy in ("degree", "pagerank", "bridge", "random"):
        part = grouped[grouped["strategy"] == strategy]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["fraction"], y=part["largest_cc_ratio"], mode="lines+markers",
            name=STRATEGY_LABELS[strategy],
            line=dict(color=color_map.get(strategy, "#94a3b8")),
        ))
    fig.update_xaxes(tickformat=".0%", title="删除比例")
    fig.update_yaxes(tickformat=".0%", title="最大连通分量占剩余节点比例")
    fig.update_layout(title="删除比例 vs 最大连通分量保持率（随机为 3 种子均值）")
    ui.render_plotly(ui.style_figure(fig, 380), left)

    fig = go.Figure()
    for strategy in ("degree", "pagerank", "bridge", "random"):
        part = grouped[grouped["strategy"] == strategy]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["fraction"], y=part["reachable_pair_ratio"], mode="lines+markers",
            name=STRATEGY_LABELS[strategy],
            line=dict(color=color_map.get(strategy, "#94a3b8")),
        ))
    fig.update_xaxes(tickformat=".0%", title="删除比例")
    fig.update_yaxes(tickformat=".0%", title="可连通地标对比例")
    fig.update_layout(title="删除比例 vs 可连通地标对比例（固定 12 个地标）")
    ui.render_plotly(ui.style_figure(fig, 380), right)

    split_part = grouped.dropna(subset=["community_split_ratio"])
    if not split_part.empty:
        fig = go.Figure()
        for strategy in ("degree", "pagerank", "bridge", "random"):
            part = split_part[split_part["strategy"] == strategy]
            if part.empty:
                continue
            fig.add_trace(go.Scatter(
                x=part["fraction"], y=part["community_split_ratio"], mode="lines+markers",
                name=STRATEGY_LABELS[strategy],
                line=dict(color=color_map.get(strategy, "#94a3b8")),
            ))
        fig.update_xaxes(tickformat=".0%", title="删除比例")
        fig.update_yaxes(tickformat=".0%", title="被拆分社区占比")
        fig.update_layout(title="删除比例 vs 原社区被拆分比例")
        ui.render_plotly(ui.style_figure(fig, 360))


def _render_view_picker(tag: str, experiments: pd.DataFrame) -> None:
    nonzero = experiments[experiments["fraction"] > 0]
    strategies = [s for s in ("degree", "pagerank", "bridge", "random")
                  if (nonzero["strategy"] == s).any()]
    if not strategies:
        return

    st.markdown("**删除前后网络对比（同一坐标的裁剪视图）**")
    controls = st.columns([1, 1, 1])
    strategy = controls[0].selectbox(
        "删除策略", strategies,
        format_func=lambda value: STRATEGY_LABELS.get(value, value),
        key="resilience_strategy",
    )
    fractions = sorted(
        nonzero[nonzero["strategy"] == strategy]["fraction"].unique().tolist()
    )
    fraction = controls[1].selectbox(
        "删除比例", fractions, format_func=lambda value: f"{value:.0%}",
        key="resilience_fraction",
    )
    seed = VIEW_RANDOM_SEED
    if strategy == "random":
        seeds = sorted(
            nonzero[nonzero["strategy"] == "random"]["seed"].dropna().unique().tolist()
        )
        seed = controls[2].selectbox(
            "随机种子", seeds,
            format_func=lambda value: str(int(value)),
            key="resilience_seed",
        )

    view = _load_view(tag, strategy, float(fraction), seed)
    selected = experiments[
        (experiments["strategy"] == strategy)
        & (experiments["fraction"] == fraction)
        & (experiments["seed"].isna() if strategy != "random" else experiments["seed"] == seed)
    ]
    if not selected.empty:
        row = selected.iloc[0]
        metric_cols = st.columns(5)
        metric_cols[0].metric("删除节点", ui.format_integer(row["removed_count"]))
        metric_cols[1].metric("剩余节点", ui.format_integer(row["remaining_nodes"]))
        metric_cols[2].metric(
            "最大连通分量", ui.format_integer(row["largest_cc_nodes"])
        )
        metric_cols[3].metric(
            "最大分量占比", ui.format_percent(row["largest_cc_ratio"])
        )
        split_value = row["community_split_ratio"]
        metric_cols[4].metric(
            "社区拆分比例",
            "不可计算" if pd.isna(split_value) else ui.format_percent(split_value),
        )
    if view is None:
        ui.empty_state(
            "results/resilience/%s/views" % tag,
            message="该组合的前后对比视图尚未生成",
        )
        return

    left, right = st.columns(2)
    ui.render_plotly(
        _network_figure(
            view,
            "删除前（%s · %s）" % (
                STRATEGY_LABELS[strategy], f"{fraction:.0%}"
            ),
            "before",
        ),
        left,
    )
    ui.render_plotly(
        _network_figure(
            view,
            "删除后（共删除 %s 个，裁剪展示被删节点前 %s 个）" % (
                ui.format_integer(view.get("removed_total")),
                ui.format_integer(view.get("removed_shown")),
            ),
            "after",
        ),
        right,
    )
    st.caption("裁剪规则：" + view.get("selection_rule", ""))
    st.caption(
        "左图红色为待删节点及其关联边；右图仅保留存活节点与边，两图使用相同坐标，"
        "删除造成的空缺可直接对照。完整指标以曲线和实验表为准。"
    )


def _render_experiment_table(experiments: pd.DataFrame) -> None:
    table = experiments.copy()
    table["strategy"] = table["strategy"].map(
        lambda value: STRATEGY_LABELS.get(value, value)
    )
    table["fraction"] = table["fraction"].map(lambda value: f"{float(value):.0%}")
    table["seed"] = table["seed"].apply(
        lambda value: "—" if pd.isna(value) or value == "" else str(int(float(value)))
    )
    rename = {
        "dataset": "数据集", "tag": "tag", "strategy": "策略", "seed": "随机种子",
        "fraction": "删除比例", "removed_count": "删除节点数",
        "remaining_nodes": "剩余节点", "largest_cc_nodes": "最大连通分量节点数",
        "largest_cc_ratio": "最大分量/剩余节点", "effective_nodes": "有效节点（最大分量）",
        "communities_evaluated": "参评社区数", "communities_split": "被拆分社区数",
        "community_split_ratio": "社区拆分比例",
        "landmark_pairs_total": "地标对总数", "landmark_pairs_reachable": "可达地标对",
        "reachable_pair_ratio": "可连通比例", "finite_path_mean": "有限路径均值",
        "runtime_seconds": "耗时（秒）",
    }
    table = table.rename(columns=rename)
    table = table.drop(columns=["数据集", "tag"], errors="ignore")
    column_config = {}
    for column in ("最大分量/剩余节点", "社区拆分比例", "可连通比例"):
        if column in table.columns:
            column_config[column] = st.column_config.NumberColumn(
                column, format="percent"
            )
    for column in ("有限路径均值", "耗时（秒）"):
        if column in table.columns:
            column_config[column] = st.column_config.NumberColumn(
                column, format="%.4f"
            )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=420,
        column_config=column_config,
    )


def _render_manual_mode(tag: str) -> None:
    """手动删除与策略实验分开；仅在本机可直接构图的 Facebook 上开放。"""
    with st.expander("手动删除节点（与四策略实验分开，数量可能不同，不可直接比较）"):
        if tag != "facebook":
            ui.empty_state(
                "results/resilience/livejournal_e1_summary.json",
                message="LiveJournal 1% 样本的手动交互暂未开放（大图计算受限），请查看正式策略实验",
            )
            return
        st.caption("输入逗号或空格分隔的节点 ID，例如 107, 1684；将删除这些节点并重算连通性。")
        raw_ids = st.text_input("待删除节点 ID", value="", key="resilience_manual_ids")
        if st.button("执行手动删除", key="resilience_manual_run"):
            try:
                ids = sorted({int(item) for item in raw_ids.replace(",", " ").split() if item})
            except ValueError:
                st.error("节点 ID 必须是整数")
                return
            if not ids:
                st.warning("请至少输入一个节点 ID")
                return
            graph, labels, landmarks = _cached_facebook_graph()
            unknown = [node for node in ids if node not in graph]
            if unknown:
                st.error("存在图中不存在的节点：%s" % unknown[:10])
                return
            from src.network_lab import resilience as engine
            metrics = engine.evaluate_deletion(graph, ids, labels, landmarks)
            cols = st.columns(4)
            cols[0].metric("删除节点数", ui.format_integer(len(ids)))
            cols[1].metric("剩余节点", ui.format_integer(metrics["remaining_nodes"]))
            cols[2].metric("最大分量节点数", ui.format_integer(metrics["largest_cc_nodes"]))
            cols[3].metric("可连通地标对比例", ui.format_percent(metrics["reachable_pair_ratio"]))
            st.caption("手动模式不与四种策略共用删除数量，不能用于公平策略比较。")


@st.cache_resource(show_spinner="正在加载 Facebook 图与社区标签…")
def _cached_facebook_graph():
    from src.network_lab import resilience as engine
    graph, _stats = engine.load_undirected_graph("facebook")
    labels, _source = engine.get_community_labels("facebook", graph)
    landmarks = engine.choose_landmarks(graph)
    return graph, labels, landmarks


def render(dataset: str) -> None:
    tag = TAG_BY_DATASET.get(dataset, dataset)
    summary = _load_summary(tag)
    if summary is None:
        ui.empty_state(
            "results/resilience/%s_summary.json" % tag,
            message="韧性实验结果尚未生成（%s）" % tag,
        )
        return

    ui.scope_line(SCOPE_TEXT.get(tag, tag))
    status = summary.get("status")
    if status == "success":
        st.success("实验状态：已完成（四策略 + 3 个随机种子）")
    else:
        st.warning("实验状态：%s（部分指标不可计算）" % status)

    params = summary.get("parameters") or {}
    input_info = summary.get("input") or {}
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "输入：%s（%s 节点 / %s 边，自环 %s、重复边 %s）；删除比例 %s；"
            "PageRank 参数 %s；地标 %s 个（种子 %s）。"
            % (
                input_info.get("input_edges_path"),
                ui.format_integer(input_info.get("nodes")),
                ui.format_integer(input_info.get("edges")),
                ui.format_integer(input_info.get("self_loops_removed")),
                ui.format_integer(input_info.get("duplicate_edges_removed")),
                "、".join("%g%%" % round(float(v) * 100, 2) for v in params.get("fractions", [])),
                (
                    "alpha=%s, tol=%s, max_iter=%s"
                    % (
                        (params.get("pagerank") or {}).get("alpha"),
                        (params.get("pagerank") or {}).get("tol"),
                        (params.get("pagerank") or {}).get("max_iter"),
                    )
                ),
                params.get("landmark_count"),
                params.get("landmark_seed"),
            )
        )

        community_source = (summary.get("result") or {}).get("community_source") or {}
        if community_source.get("verification"):
            verification = community_source["verification"]
            st.caption(
                "社区标签：%s（seed=%s），与 B 汇总校验：社区 %s、最大社区 %s、模块度 %s 均一致。"
                % (
                    community_source.get("algorithm"),
                    community_source.get("seed"),
                    verification.get("computed_communities"),
                    verification.get("computed_largest"),
                    verification.get("computed_modularity"),
                )
            )
        elif community_source.get("available") is False:
            st.caption("社区标签：%s（%s）；社区桥接策略与社区拆分指标不可计算。"
                       % (community_source.get("algorithm"), community_source.get("reason")))

        pr_source = (summary.get("result") or {}).get("pagerank_source") or {}
        if pr_source:
            verification = pr_source.get("top20_verification") or {}
            scope_check = pr_source.get("scope_check") or {}
            convergence = pr_source.get("convergence") or {}
            if verification.get("available"):
                st.caption(
                    "PageRank：%s；%s 轮收敛（l1 残差 %.1e）；与同口径 C Top20 交叉校验"
                    "重合 %s/20、完全一致=%s。"
                    % (
                        pr_source.get("source"),
                        convergence.get("iterations"),
                        convergence.get("final_l1_delta") or 0.0,
                        verification.get("overlap"),
                        "是" if verification.get("exact_match") else "否",
                    )
                )
            elif scope_check.get("same_scope") is False:
                st.caption(
                    "PageRank：%s（%s 轮收敛）；未与 C 排名比较——%s。"
                    % (
                        pr_source.get("source"),
                        convergence.get("iterations"),
                        scope_check.get("reason") or "图口径不同",
                    )
                )
            else:
                st.caption("PageRank 来源：%s。" % pr_source.get("source", "未知"))

    experiments = _load_experiments(tag)
    if experiments.empty:
        ui.empty_state("results/resilience/%s_experiments.csv" % tag)
        return

    st.subheader("策略对比")
    _render_curves(experiments)

    st.subheader("单次实验明细（含全部随机种子）")
    _render_experiment_table(experiments)

    _render_view_picker(tag, experiments)

    _render_manual_mode(tag)

    limitations = summary.get("limitations") or []
    if limitations:
        st.markdown("**已知限制**")
        for item in limitations:
            st.caption("· " + item)
    files = (summary.get("result") or {}).get("files") or {}
    ui.source_caption([
        files.get("summary", "results/resilience/%s_summary.json" % tag),
        files.get("experiments", "results/resilience/%s_experiments.csv" % tag),
        files.get("views_dir", "results/resilience/%s/views" % tag),
    ])
