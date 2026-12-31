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


def _load_explanation_records(tag: str) -> list[dict]:
    path = LINK_PREDICTION_DIR / ("%s_explanations.csv" % tag)
    if not path.is_file():
        return []
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ):
        return []
    records = []
    for row in frame.to_dict(orient="records"):
        neighbors = row.get("common_neighbors")
        records.append(
            {
                "algorithm": row.get("algorithm"),
                "algorithm_label": row.get("algorithm_label"),
                "rank": int(row.get("rank")),
                "candidate_id": row.get("candidate_id"),
                "src": int(row.get("src")),
                "dst": int(row.get("dst")),
                "score": float(row.get("score")),
                "is_positive_validation_edge": bool(
                    row.get("is_positive_validation_edge")
                ),
                "hit": bool(row.get("hit")),
                "common_neighbors_count": int(
                    row.get("common_neighbors_count")
                ),
                "union_size": int(row.get("union_size")),
                "common_neighbors": []
                if pd.isna(neighbors) or not str(neighbors)
                else [int(value) for value in str(neighbors).split(";")],
                "local_feature_values": json.loads(
                    row.get("local_feature_values_json") or "{}"
                ),
                "contributions": json.loads(
                    row.get("contributions_json") or "[]"
                ),
                "ppr_iterations": None
                if pd.isna(row.get("ppr_iterations"))
                else int(row.get("ppr_iterations")),
                "ppr_converged": None
                if pd.isna(row.get("ppr_converged"))
                else bool(row.get("ppr_converged")),
                "reason": row.get("reason"),
            }
        )
    return records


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


def _metric_table(summary: dict, subset: str = "overall") -> pd.DataFrame:
    result = summary.get("result") or {}
    parameters = summary.get("parameters") or {}
    algorithms = (result.get("evaluation_subsets") or {}).get(subset, [])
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
            "AUC均值": round(float((item.get("auc") or {}).get("mean", 0.0)), 4),
            "AUC标准差": round(float((item.get("auc") or {}).get("std", 0.0)), 4),
        }
        for k in k_values:
            precision = ((item.get("precision_at_k") or {}).get(str(k)) or {}).get("mean")
            recall = ((item.get("recall_at_k") or {}).get(str(k)) or {}).get("mean")
            row["P@%d" % k] = None if precision is None else round(float(precision), 4)
            row["R@%d" % k] = None if recall is None else round(float(recall), 4)
        zero_count = (item.get("score_zero_count") or {}).get("mean")
        row["平均零分候选数"] = None if zero_count is None else round(float(zero_count), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def build_auc_figure(metrics: pd.DataFrame) -> go.Figure:
    ordered = metrics.copy()
    fig = px.bar(
        ordered,
        x="算法",
        y="AUC均值",
        text="AUC均值",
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
    columns[0].metric("清洗后原图边", ui.format_integer(candidate.get("original_clean_edges")))
    columns[1].metric("每组训练边", ui.format_integer(candidate.get("train_edges")))
    columns[2].metric("重复划分数", ui.format_integer(candidate.get("replicates")))
    columns = st.columns(3)
    columns[0].metric(
        "每组候选正边",
        ui.format_integer(candidate.get("evaluated_positive_candidates")),
    )
    columns[1].metric(
        "每组随机/困难负样本",
        "%s / %s"
        % (
            ui.format_integer(candidate.get("random_negative_candidates")),
            ui.format_integer(candidate.get("hard_negative_candidates")),
        ),
    )
    columns[2].metric(
        "全部重复候选观测",
        ui.format_integer(candidate.get("candidate_total_across_replicates")),
    )
def _render_metrics(summary: dict) -> None:
    result = summary.get("result") or {}
    labels = result.get("evaluation_subset_labels") or {
        "overall": "全部候选",
        "random_negative": "随机负样本",
        "hard_negative": "困难负样本",
    }
    subset = st.selectbox(
        "评测候选集合",
        options=list(labels),
        format_func=lambda value: labels.get(value, value),
        key="link_prediction_subset_%s" % summary.get("tag"),
    )
    metrics = _metric_table(summary, subset)
    if metrics.empty:
        ui.empty_state(
            "results/link_prediction/%s_metrics.csv" % summary.get("tag")
        )
        return
    st.subheader("评测结果")
    st.dataframe(metrics, hide_index=True, width="stretch")
    ui.render_plotly(build_auc_figure(metrics))
    parameters = summary.get("parameters") or {}
    st.caption(
        "AUC 使用并列平均秩；P@K/Recall@K 的 K=%s。"
        "Precision@K 的分母为 K，Recall@K 的分母为该抽样候选集中的全部验证正边。"
        % "、".join(str(value) for value in parameters.get("k_values") or [])
    )
    ppr = result.get("ppr_diagnostics") or {}
    if ppr:
        st.caption(
            "PPR：共 %s 个源节点观测，%s 个在容差 %s 内收敛，未收敛 %s 个；"
            "统一最大迭代 %s 轮，平均迭代 %s 轮。"
            % (
                ui.format_integer(ppr.get("source_observations")),
                ui.format_integer(ppr.get("converged_source_observations")),
                ppr.get("tolerance"),
                ui.format_integer(ppr.get("unconverged_source_observations")),
                ppr.get("max_iter"),
                ppr.get("mean_iterations_per_source_observation"),
            )
        )
        converged_metrics = ppr.get("converged_subset_metrics") or []
        unconverged_metrics = ppr.get("unconverged_subset_metrics") or []
        if converged_metrics:
            auc = converged_metrics[0].get("auc") or {}
            st.caption(
                "PPR 收敛候选子集 AUC：%s ± %s（%s 组可评测）。"
                % (
                    ui.format_decimal(auc.get("mean")),
                    ui.format_decimal(auc.get("std")),
                    converged_metrics[0].get("replicates"),
                )
            )
        else:
            st.caption("PPR 收敛子集：没有同时包含正负样本且达到 K 要求的可评测组。")
        if unconverged_metrics:
            auc = unconverged_metrics[0].get("auc") or {}
            st.caption(
                "PPR 未收敛候选子集 AUC：%s ± %s（按统一上限停止，结果仅作固定预算诊断）。"
                % (ui.format_decimal(auc.get("mean")), ui.format_decimal(auc.get("std")))
            )
        else:
            st.caption("PPR 未收敛子集：没有可独立评测的正负候选组合。")


def _render_distributions(tag: str, summary: dict) -> None:
    scores = _load_csv(tag, "scores")
    figure = build_score_distribution_figure(scores)
    if not figure.data:
        ui.empty_state("results/link_prediction/%s_scores.csv" % tag)
        return
    st.subheader("分数分布")
    ui.render_plotly(figure)
    st.caption("每个点对应同一抽样候选对；五列分数在同一训练图和同一候选集上计算。")


def _render_examples(summary: dict) -> None:
    result = summary.get("result") or {}
    examples = _load_explanation_records(summary.get("tag")) or result.get("examples") or []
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

    ui.page_heading("拓扑留出关系预测实验 · %s" % DATASET_NAMES[dataset])
    st.warning(
        "这是拓扑留出关系预测实验，用于检验算法在留出关系上的排序能力，"
        "不是对真实未来关系的预测。"
    )
    ui.scope_line(_scope_text(summary))
    input_info = summary.get("input") or {}
    status = summary.get("status")
    if status == "success":
        st.success("实验状态：已完成；五种算法使用同一训练图和同一抽样候选集")
    else:
        st.warning("实验状态：%s" % status)
    _render_candidate_summary(summary)
    candidate = (
        (summary.get("result") or {}).get("candidate_summary") or {}
    )
    parameters = summary.get("parameters") or {}
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "输入清洗：原始边 %s，删除自环 %s，删除重复边 %s，清洗后唯一边 %s。"
            % (
                ui.format_integer(input_info.get("input_edge_rows")),
                ui.format_integer(input_info.get("self_loops_removed")),
                ui.format_integer(input_info.get("duplicate_edges_removed")),
                ui.format_integer(input_info.get("edges")),
            )
        )
        st.caption(
            "参数：验证留出 %s，负样本/候选正边比例 %s，split_seed=%s，"
            "PPR damping=%s、max_iter=%s、tol=%s。"
            % (
                ui.format_percent(parameters.get("validation_fraction")),
                parameters.get("negative_ratio"),
                parameters.get("split_seed"),
                (parameters.get("ppr") or {}).get("damping"),
                (parameters.get("ppr") or {}).get("max_iter"),
                (parameters.get("ppr") or {}).get("tolerance"),
            )
        )
        st.caption(
            "重复设置：独立划分 %s 组；每组负样本/候选正边比例：随机=%s、困难=%s；"
            "每组候选正边上限=%s。"
            % (
                parameters.get("replicates"),
                parameters.get("negative_ratio"),
                parameters.get("hard_negative_ratio"),
                parameters.get("max_evaluated_positives"),
            )
        )
        st.caption(
            "候选范围：每组由验证正边随机子集、随机非边和困难非边组成；"
            "困难负样本优先取训练图二跳非边，不足时从同训练支撑度层补充。"
            "全部评测均在每组抽样候选集内，并跨 %s 组独立划分报告均值与标准差。"
            % ui.format_integer(candidate.get("replicates"))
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
            "results/link_prediction/%s_explanations.csv" % tag,
        ]
    )
