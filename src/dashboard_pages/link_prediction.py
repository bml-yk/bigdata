# -*- coding: utf-8 -*-
"""模块 5：拓扑留出关系预测实验页面（F）。

页面只读取 results/link_prediction/ 下由正式脚本生成的汇总和明细；
结论限定在抽样候选集内，不使用“真实未来预测”表述。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_ui as ui


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LINK_PREDICTION_DIR = PROJECT_ROOT / "results" / "link_prediction"
TAG_BY_DATASET = {"facebook": "facebook", "livejournal": "livejournal_e1"}
DATASET_NAMES = {"facebook": "Facebook", "livejournal": "LiveJournal"}
ALGORITHM_ORDER = (
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
    "personalized_pagerank",
)
ALGORITHM_LABELS = {
    "common_neighbors": "共同好友/共同中介数",
    "jaccard": "Jaccard",
    "adamic_adar": "Adamic-Adar",
    "resource_allocation": "资源分配",
    "personalized_pagerank": "Personalized PageRank",
}


def _load_summary(tag: str) -> dict | None:
    path = LINK_PREDICTION_DIR / ("%s_summary.json" % tag)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("module") != "link_prediction" or payload.get("tag") != tag:
        return None
    return payload


def _load_csv(tag: str, kind: str) -> pd.DataFrame:
    path = LINK_PREDICTION_DIR / ("%s_%s.csv" % (tag, kind))
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ):
        return pd.DataFrame()


def _scope_text(summary: dict) -> str:
    scope = summary.get("scope") or {}
    tag = summary.get("tag") or "未标注"
    graph_type = scope.get("graph_type")
    if scope.get("graph_scope") == "full":
        base = "全量（%s）" % tag
    else:
        fraction = scope.get("sample_frac")
        sample = "抽样" if fraction is None else "%.0f%% %s" % (
            float(fraction) * 100,
            "边抽样" if scope.get("sample_mode") == "edge" else "抽样",
        )
        base = "%s（%s）" % (sample, tag)
    if graph_type == "directed":
        return base + " · 有向关注图 · 候选为有向 (src, dst)"
    return base + " · 无向好友图 · 每条训练边在 PPR 中双向通行"


def _metric_table(summary: dict) -> pd.DataFrame:
    result = summary.get("result") or {}
    parameters = summary.get("parameters") or {}
    algorithms = result.get("algorithms") or []
    by_name = {
        item.get("algorithm"): item
        for item in algorithms
        if isinstance(item, dict)
    }
    k_values = [int(value) for value in parameters.get("k_values") or []]
    rows = []
    for algorithm in ALGORITHM_ORDER:
        item = by_name.get(algorithm)
        if not item:
            continue
        row = {
            "算法": item.get("label", ALGORITHM_LABELS[algorithm]),
            "AUC": round(float(item.get("auc", 0.0)), 4),
        }
        for k in k_values:
            precision = (item.get("precision_at_k") or {}).get(str(k))
            recall = (item.get("recall_at_k") or {}).get(str(k))
            row["P@%d" % k] = None if precision is None else round(float(precision), 4)
            row["R@%d" % k] = None if recall is None else round(float(recall), 4)
        distribution = item.get("score_distribution") or {}
        row["中位分数"] = distribution.get("p50")
        row["零分候选数"] = distribution.get("zero_count")
        rows.append(row)
    return pd.DataFrame(rows)


def build_auc_figure(metrics: pd.DataFrame) -> go.Figure:
    ordered = metrics.copy()
    fig = px.bar(
        ordered,
        x="算法",
        y="AUC",
        text="AUC",
        title="拓扑留出实验：五种算法的 ROC AUC（同一抽样候选集）",
        color="算法",
        color_discrete_sequence=[
            "#38bdf8", "#2dd4bf", "#a78bfa", "#fbbf24", "#f472b6"
        ],
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_yaxes(range=[0.0, 1.08], title="AUC")
    fig.update_layout(showlegend=False)
    return ui.style_figure(fig, height=420)


def build_score_distribution_figure(scores: pd.DataFrame) -> go.Figure:
    required = set(ALGORITHM_ORDER) | {"label"}
    if scores.empty or not required.issubset(scores.columns):
        return go.Figure()
    long = scores.melt(
        id_vars=["label"],
        value_vars=list(ALGORITHM_ORDER),
        var_name="algorithm",
        value_name="score",
    )
    long["algorithm"] = long["algorithm"].map(ALGORITHM_LABELS)
    long["样本"] = long["label"].map({1: "验证正边", 0: "抽样负样本"})
    fig = px.box(
        long,
        x="algorithm",
        y="score",
        color="样本",
        points=False,
        title="候选集内分数分布（按验证正边 / 负样本）",
        labels={"algorithm": "算法", "score": "预测分数"},
        color_discrete_map={"验证正边": "#2dd4bf", "抽样负样本": "#f472b6"},
    )
    fig.update_layout(legend_title_text="")
    return ui.style_figure(fig, height=430)


def _render_candidate_summary(summary: dict) -> None:
    result = summary.get("result") or {}
    candidate = result.get("candidate_summary") or {}
    columns = st.columns(3)
    columns[0].metric(
        "清洗后原图边", ui.format_integer(candidate.get("original_clean_edges"))
    )
    columns[1].metric("训练边", ui.format_integer(candidate.get("train_edges")))
    columns[2].metric(
        "全部验证正边",
        ui.format_integer(candidate.get("validation_positive_edges_total")),
    )
    columns = st.columns(3)
    columns[0].metric(
        "本实验候选正边",
        ui.format_integer(candidate.get("evaluated_positive_candidates")),
    )
    columns[1].metric(
        "抽样负样本", ui.format_integer(candidate.get("negative_candidates"))
    )
    columns[2].metric(
        "候选总数", ui.format_integer(candidate.get("candidate_total"))
    )
    st.caption(
        "候选范围：抽样候选集内（验证正边随机子集 + 原图非边随机负样本）；"
        "训练边与全部验证正边之和等于清洗后原图边。"
    )


def _render_metrics(summary: dict) -> None:
    metrics = _metric_table(summary)
    if metrics.empty:
        ui.empty_state(
            "results/link_prediction/%s_metrics.csv" % summary.get("tag")
        )
        return
    st.subheader("评测结果")
    st.dataframe(metrics, hide_index=True, width="stretch")
    st.plotly_chart(build_auc_figure(metrics), width="stretch", theme=None)
    parameters = summary.get("parameters") or {}
    st.caption(
        "AUC 使用并列平均秩；P@K/Recall@K 的 K=%s。"
        "Precision@K 的分母为 K，Recall@K 的分母为该抽样候选集中的全部验证正边。"
        % "、".join(str(value) for value in parameters.get("k_values") or [])
    )
    ppr = (summary.get("result") or {}).get("ppr_summary") or {}
    if ppr:
        st.caption(
            "PPR：评估 %s 个源节点，%s 个在容差 %s 内收敛；"
            "其余按固定最多 %s 轮停止，候选平均迭代 %s 轮。"
            % (
                ui.format_integer(ppr.get("sources_evaluated")),
                ui.format_integer(ppr.get("sources_converged")),
                ppr.get("tolerance"),
                ppr.get("max_iter"),
                ppr.get("mean_iterations_per_candidate_source"),
            )
        )


def _render_distributions(tag: str, summary: dict) -> None:
    scores = _load_csv(tag, "scores")
    figure = build_score_distribution_figure(scores)
    if not figure.data:
        ui.empty_state("results/link_prediction/%s_scores.csv" % tag)
        return
    st.subheader("分数分布")
    st.plotly_chart(figure, width="stretch", theme=None)
    st.caption("每个点对应同一抽样候选对；五列分数在同一训练图和同一候选集上计算。")


def _render_examples(summary: dict) -> None:
    result = summary.get("result") or {}
    examples = result.get("examples") or []
    if not isinstance(examples, list) or not examples:
        ui.empty_state(
            "results/link_prediction/%s_examples.csv" % summary.get("tag")
        )
        return
    st.subheader("推荐关系与原因")
    algorithm = st.selectbox(
        "选择算法",
        options=list(ALGORITHM_ORDER),
        format_func=lambda value: ALGORITHM_LABELS[value],
        key="link_prediction_algorithm_%s" % summary.get("tag"),
    )
    algorithm_examples = [
        item
        for item in examples
        if isinstance(item, dict) and item.get("algorithm") == algorithm
    ]
    if not algorithm_examples:
        ui.empty_state(
            "results/link_prediction/%s_examples.csv" % summary.get("tag")
        )
        return
    overview = pd.DataFrame(
        [
            {
                "排名": int(item.get("rank", 0)),
                "源节点": int(item.get("src", 0)),
                "目标节点": int(item.get("dst", 0)),
                "分数": round(float(item.get("score", 0.0)), 6),
                "验证结果": "命中验证正边"
                if item.get("is_positive_validation_edge")
                else "未命中（负样本）",
            }
            for item in algorithm_examples
        ]
    )
    st.dataframe(overview, hide_index=True, width="stretch")

    relation_id = st.selectbox(
        "点击查看关系原因",
        options=[item.get("candidate_id") for item in algorithm_examples],
        format_func=lambda value: next(
            "%d. %s → %s" % (
                int(item["rank"]),
                int(item["src"]),
                int(item["dst"]),
            )
            for item in algorithm_examples
            if item.get("candidate_id") == value
        ),
        key="link_prediction_relation_%s_%s" % (summary.get("tag"), algorithm),
    )
    selected = next(
        item for item in algorithm_examples if item.get("candidate_id") == relation_id
    )
    columns = st.columns(4)
    columns[0].metric("排名", ui.format_integer(selected.get("rank")))
    columns[1].metric(
        "预测分数", ui.format_decimal(selected.get("score"))
    )
    columns[2].metric(
        "共同中介数", ui.format_integer(selected.get("common_neighbors_count"))
    )
    columns[3].metric(
        "验证结果",
        "命中验证正边"
        if selected.get("is_positive_validation_edge")
        else "未命中",
    )
    st.info(selected.get("reason", "暂无原因"))
    neighbors = selected.get("common_neighbors") or []
    st.caption(
        "训练图中的共同中介：%s"
        % ("、".join(str(value) for value in neighbors) if neighbors else "无")
    )
    contributions = selected.get("contributions") or []
    if contributions:
        detail = pd.DataFrame(
            [
                {
                    "中介节点": item.get("intermediate"),
                    "训练支撑度": item.get("training_support_degree"),
                    "CN 贡献": item.get("common_neighbor_contribution"),
                    "AA 权重 1/ln(deg)": item.get("adamic_adar_weight"),
                    "RA 权重 1/deg": item.get("resource_allocation_weight"),
                }
                for item in contributions
            ]
        )
        st.dataframe(detail, hide_index=True, width="stretch")
    else:
        st.caption(
            "Personalized PageRank 是单源随机游走得分，不对应可逐条相加的训练边贡献；"
            "因此这里不用局部 AA/RA 权重冒充 PPR 分解。"
        )


def render(dataset: str) -> None:
    """D 公共导航入口：dataset ∈ {facebook, livejournal}。"""
    tag = TAG_BY_DATASET.get(dataset)
    if tag is None:
        ui.empty_state("dataset=%s" % dataset)
        return
    summary = _load_summary(tag)
    if summary is None:
        ui.empty_state("results/link_prediction/%s_summary.json" % tag)
        return

    st.subheader("拓扑留出关系预测实验 · %s" % DATASET_NAMES[dataset])
    st.warning(
        "这是拓扑留出关系预测实验，用于检验算法在留出关系上的排序能力，"
        "不是对真实未来关系的预测。"
    )
    ui.scope_line(_scope_text(summary))
    input_info = summary.get("input") or {}
    st.caption(
        "输入清洗：原始边 %s，删除自环 %s，删除重复边 %s，清洗后唯一边 %s。"
        % (
            ui.format_integer(input_info.get("input_edge_rows")),
            ui.format_integer(input_info.get("self_loops_removed")),
            ui.format_integer(input_info.get("duplicate_edges_removed")),
            ui.format_integer(input_info.get("edges")),
        )
    )
    status = summary.get("status")
    if status == "success":
        st.success("实验状态：已完成；五种算法使用同一训练图和同一抽样候选集")
    else:
        st.warning("实验状态：%s" % status)
    _render_candidate_summary(summary)
    st.caption(
        "参数：验证留出 %s，负样本/候选正边比例 %s，split_seed=%s，"
        "PPR damping=%s、max_iter=%s、tol=%s。"
        % (
            ui.format_percent(
                (summary.get("parameters") or {}).get("validation_fraction")
            ),
            (summary.get("parameters") or {}).get("negative_ratio"),
            (summary.get("parameters") or {}).get("split_seed"),
            ((summary.get("parameters") or {}).get("ppr") or {}).get("damping"),
            ((summary.get("parameters") or {}).get("ppr") or {}).get("max_iter"),
            ((summary.get("parameters") or {}).get("ppr") or {}).get("tolerance"),
        )
    )
    _render_metrics(summary)
    _render_distributions(tag, summary)
    _render_examples(summary)
    ui.source_caption(
        [
            "results/link_prediction/%s_summary.json" % tag,
            "results/link_prediction/%s_metrics.csv" % tag,
            "results/link_prediction/%s_scores.csv" % tag,
            "results/link_prediction/%s_examples.csv" % tag,
        ]
    )
