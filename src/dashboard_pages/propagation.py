# -*- coding: utf-8 -*-
"""C page: independent-cascade information propagation simulation."""
from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_ui as ui
from src.network_lab import framework
from src.network_lab.propagation import (
    DEFAULT_BASE_SEED,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_PROBABILITY,
    DEFAULT_REPEATS,
    DEFAULT_SEED_COUNT,
    STRATEGIES,
    STRATEGY_LABELS,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT / "results"
DATASET_TAGS = {"facebook": "facebook", "livejournal": "livejournal_e1"}
DATASET_NAMES = {"facebook": "Facebook", "livejournal": "LiveJournal"}
STRATEGY_COLORS = {
    "degree": "#38bdf8",
    "pagerank": "#f59e0b",
    "kcore": "#34d399",
    "cross_community": "#a78bfa",
    "random": "#fb7185",
}


def _summary_root(root=None) -> Path:
    return Path(root) if root is not None else Path(RESULTS_ROOT)


def load_summary(tag: str, root=None):
    """Load a validated propagation result envelope, failing closed."""
    return framework.load_module_summary(
        module="propagation",
        tag=tag,
        root=_summary_root(root),
    )


def load_result_csv(tag: str, suffix: str, root=None) -> pd.DataFrame:
    path = _summary_root(root) / "propagation" / ("%s_%s.csv" % (tag, suffix))
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError):
        return pd.DataFrame()


def _strategy_order(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "strategy" not in frame.columns:
        return frame
    order = {strategy: index for index, strategy in enumerate(STRATEGIES)}
    return frame.assign(
        _strategy_order=frame["strategy"].map(order).fillna(99)
    ).sort_values(["_strategy_order"]).drop(columns="_strategy_order")


def build_coverage_figure(curves: pd.DataFrame) -> go.Figure:
    """Plot mean cumulative coverage with run-to-run standard deviation."""
    fig = go.Figure()
    for strategy in STRATEGIES:
        if curves.empty or "strategy" not in curves.columns:
            continue
        subset = curves[curves["strategy"] == strategy].sort_values("round")
        if subset.empty:
            continue
        y = subset["mean_coverage"].astype(float) * 100.0
        std = (
            subset["std_coverage"].astype(float) * 100.0
            if "std_coverage" in subset
            else np.zeros(len(subset))
        )
        fig.add_trace(
            go.Scatter(
                x=subset["round"].astype(int),
                y=y,
                mode="lines+markers",
                name=STRATEGY_LABELS[strategy],
                legendgroup=strategy,
                line={"color": STRATEGY_COLORS[strategy], "width": 3},
                marker={"size": 5, "color": STRATEGY_COLORS[strategy]},
                error_y={
                    "type": "data",
                    "array": std.tolist(),
                    "visible": True,
                    "color": STRATEGY_COLORS[strategy],
                    "thickness": 1.2,
                    "width": 4,
                },
                hovertemplate=(
                    "轮次 %{x}<br>平均累计覆盖率 %{y:.2f}%<extra>"
                    + STRATEGY_LABELS[strategy]
                    + "</extra>"
                ),
            )
        )
    fig.update_layout(
        title="独立级联传播模拟：五种策略的传播曲线",
        xaxis_title="传播轮次",
        yaxis_title="累计覆盖率（%）",
        legend_title_text="种子策略",
        hovermode="x unified",
    )
    fig.update_xaxes(dtick=1)
    return ui.style_figure(fig, height=480)


def build_final_coverage_figure(strategies: pd.DataFrame) -> go.Figure:
    ordered = _strategy_order(strategies)
    x = [STRATEGY_LABELS[item] for item in ordered.get("strategy", [])]
    y = ordered.get("final_coverage_mean", pd.Series(dtype=float)).astype(float) * 100.0
    errors = (
        ordered.get("final_coverage_std", pd.Series(dtype=float)).astype(float) * 100.0
    )
    fig = go.Figure(
        go.Bar(
            x=x,
            y=y,
            error_y={"type": "data", "array": errors.tolist(), "visible": True},
            marker={"color": [STRATEGY_COLORS.get(item, "#38bdf8") for item in ordered.get("strategy", [])]},
            hovertemplate="%{x}<br>平均最终覆盖率 %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="独立级联传播模拟：最终覆盖率",
        xaxis_title="种子策略",
        yaxis_title="最终覆盖率（%）",
    )
    return ui.style_figure(fig, height=420)


def build_seed_efficiency_figure(strategies: pd.DataFrame) -> go.Figure:
    ordered = _strategy_order(strategies)
    x = [STRATEGY_LABELS[item] for item in ordered.get("strategy", [])]
    y = ordered.get(
        "unit_new_coverage_mean", pd.Series(dtype=float)
    ).astype(float)
    errors = ordered.get(
        "unit_new_coverage_std", pd.Series(dtype=float)
    ).astype(float)
    fig = go.Figure(
        go.Bar(
            x=x,
            y=y,
            error_y={"type": "data", "array": errors.tolist(), "visible": True},
            marker={"color": [STRATEGY_COLORS.get(item, "#38bdf8") for item in ordered.get("strategy", [])]},
            hovertemplate="%{x}<br>每种子新增覆盖 %{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="独立级联传播模拟：每个种子的新增覆盖",
        xaxis_title="种子策略",
        yaxis_title="新增覆盖节点数 / 种子数",
    )
    return ui.style_figure(fig, height=420)


def build_overlap_heatmap(overlap: pd.DataFrame) -> go.Figure:
    labels = [STRATEGY_LABELS[strategy] for strategy in STRATEGIES]
    matrix = np.full((len(STRATEGIES), len(STRATEGIES)), np.nan, dtype=float)
    if not overlap.empty:
        for row in overlap.itertuples(index=False):
            if row.strategy_a in STRATEGIES and row.strategy_b in STRATEGIES:
                matrix[STRATEGIES.index(row.strategy_a), STRATEGIES.index(row.strategy_b)] = float(
                    row.mean_jaccard
                )
    text = [
        ["" if not np.isfinite(value) else "%.3f" % value for value in row]
        for row in matrix
    ]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            zmin=0.0,
            zmax=1.0,
            colorscale=[
                [0.0, "#0f172a"],
                [0.35, "#164e63"],
                [0.7, "#0e7490"],
                [1.0, "#f59e0b"],
            ],
            colorbar={"title": {"text": "平均 Jaccard"}},
            hovertemplate=(
                "策略 A：%{y}<br>策略 B：%{x}<br>平均 Jaccard：%{z:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="策略 B")
    fig.update_yaxes(title="策略 A", autorange="reversed")
    fig.update_layout(title="独立级联传播模拟：最终覆盖集合的平均 Jaccard 重叠")
    return ui.style_figure(fig, height=500)


def build_target_table(targets: pd.DataFrame) -> pd.DataFrame:
    if targets.empty:
        return pd.DataFrame()
    ordered = _strategy_order(targets)
    rows = []
    for row in ordered.itertuples(index=False):
        reached_runs = int(getattr(row, "reached_runs", 0) or 0)
        repeats = int(getattr(row, "repeats", 0) or 0)
        reached_rate = float(getattr(row, "reached_rate", 0.0) or 0.0)
        if reached_runs > 0 and pd.notna(getattr(row, "mean_rounds", None)):
            mean_text = ui.format_decimal(getattr(row, "mean_rounds"))
            median_text = ui.format_decimal(getattr(row, "median_rounds", None))
        else:
            mean_text = "未达到"
            median_text = "未达到"
        rows.append(
            {
                "目标覆盖率": "%d%%" % int(row.target_percent),
                "种子策略": STRATEGY_LABELS.get(row.strategy, row.strategy),
                "达到次数": "%d / %d" % (reached_runs, repeats),
                "达到比例": "%.1f%%" % (reached_rate * 100.0),
                "平均轮次": mean_text,
                "中位轮次": median_text,
            }
        )
    return pd.DataFrame(rows)


def _scope_text(summary: dict) -> str:
    scope = summary.get("scope") or {}
    tag = summary.get("tag") or "未标注"
    graph_scope = scope.get("graph_scope")
    if graph_scope == "full":
        text = "全量（%s）" % tag
    else:
        fraction = scope.get("sample_frac")
        if fraction is None:
            text = "抽样（%s）" % tag
        else:
            unit = "边抽样" if scope.get("sample_mode") == "edge" else "抽样"
            text = "%.0f%% %s（%s）" % (float(fraction) * 100, unit, tag)
    direction = "有向传播" if scope.get("graph_type") == "directed" else "无向传播"
    return "%s · %s" % (text, direction)


def _seed_detail_table(
    seeds: pd.DataFrame,
    strategy: str,
    seed_set: str,
    degree_metric: str,
) -> pd.DataFrame:
    subset = seeds[
        (seeds["strategy"] == strategy) & (seeds["seed_set"] == seed_set)
    ].sort_values("seed_rank")
    if subset.empty:
        return pd.DataFrame()
    if degree_metric == "out_degree":
        columns = {
            "seed_rank": "排名",
            "node_id": "节点 ID",
            "community_id": "社区",
            "out_degree": "出度（有向传播）",
            "in_degree": "入度",
            "projected_degree": "无向投影度",
            "pagerank": "PageRank",
            "core_number": "核心数",
            "cross_community_score": "跨社区出边数",
        }
    else:
        columns = {
            "seed_rank": "排名",
            "node_id": "节点 ID",
            "community_id": "社区",
            "projected_degree": "无向度",
            "pagerank": "PageRank",
            "core_number": "核心数",
            "cross_community_score": "跨社区边数",
        }
    available = {key: label for key, label in columns.items() if key in subset.columns}
    return subset[list(available)].rename(columns=available).reset_index(drop=True)


def _render_parameters(summary: dict, strategies: pd.DataFrame) -> None:
    params = summary.get("parameters") or {}
    scope_text = _scope_text(summary)
    columns = st.columns(6)
    columns[0].metric("种子数量 K", ui.format_integer(params.get("seed_count")))
    probability = params.get("probability")
    columns[1].metric(
        "传播概率 p",
        "暂无结果" if probability is None else "%.4f" % float(probability),
    )
    columns[2].metric("重复次数", ui.format_integer(params.get("repeats")))
    columns[3].metric("最大轮次", ui.format_integer(params.get("max_rounds")))
    columns[4].metric("随机种子组数", ui.format_integer(params.get("repeats")))
    columns[5].metric("策略数量", ui.format_integer(len(strategies)))
    ui.scope_line(scope_text)
    st.caption(
        "口径：%s；所有策略共用同一传播概率，同一重复编号共享同一组边阈值。"
        % scope_text
    )


def _render_strategy_table(strategies: pd.DataFrame) -> None:
    if strategies.empty:
        return
    ordered = _strategy_order(strategies)
    table = pd.DataFrame(
        {
            "种子策略": [STRATEGY_LABELS.get(item, item) for item in ordered["strategy"]],
            "平均最终覆盖": [
                "%.2f%%" % (float(value) * 100.0)
                for value in ordered["final_coverage_mean"]
            ],
            "标准差": [
                "%.2f%%" % (float(value) * 100.0)
                for value in ordered["final_coverage_std"]
            ],
            "每种子新增覆盖": [
                "%.2f" % float(value) for value in ordered["unit_new_coverage_mean"]
            ],
            "胜出次数": [
                "%.1f" % float(value) for value in ordered["wins"]
            ],
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")


def _render_provenance(summary: dict) -> None:
    params = summary.get("parameters") or {}
    provenance = summary.get("provenance") or {}
    result = summary.get("result") or {}
    official = bool(result.get("official_result", params.get("run_kind") == "official"))
    label = "正式结果（已提交）" if official else "交互临时结果（仅当前会话）"
    st.caption(
        "结果性质：%s；生成时间：%s；脚本：%s"
        % (
            label,
            provenance.get("generated_at_utc", "暂无结果"),
            provenance.get("script", "暂无结果"),
        )
    )
    with st.expander("查看溯源信息", expanded=False):
        st.json(
            {
                "run_kind": params.get("run_kind", "official"),
                "official_result": official,
                "dataset": summary.get("dataset"),
                "tag": summary.get("tag"),
                "scope": summary.get("scope"),
                "parameters": params,
                "input": summary.get("input"),
                "provenance": provenance,
                "files": result.get("files") or {},
            }
        )


def _render_run_form(tag: str, summary: dict) -> None:
    params = summary.get("parameters") or {}
    nodes = int((summary.get("input") or {}).get("vertices") or 1)
    with st.expander("按新参数重新运行临时模拟（不覆盖正式结果）", expanded=False):
        st.caption(
            "交互重跑会在内存中完成全部重复实验，仅保存在当前页面会话，不写入或覆盖 "
            "results/propagation/ 正式结果；运行期间不会先显示占位曲线。"
            "需要本机存在 Parquet 输入及 PageRank、k-core、社区归属资产。"
        )
        with st.form(key="propagation_run_form_%s" % tag):
            columns = st.columns(5)
            probability = columns[0].number_input(
                "传播概率 p",
                min_value=0.0,
                max_value=1.0,
                value=float(params.get("probability", DEFAULT_PROBABILITY)),
                step=0.01,
                format="%.2f",
                key="propagation_probability_%s" % tag,
            )
            seed_count = columns[1].number_input(
                "种子数量 K",
                min_value=1,
                max_value=max(1, nodes),
                value=min(max(1, int(params.get("seed_count", DEFAULT_SEED_COUNT))), nodes),
                step=1,
                key="propagation_seed_count_%s" % tag,
            )
            repeats = columns[2].number_input(
                "重复次数",
                min_value=3,
                max_value=200,
                value=max(3, int(params.get("repeats", DEFAULT_REPEATS))),
                step=1,
                key="propagation_repeats_%s" % tag,
            )
            max_rounds = columns[3].number_input(
                "最大轮次",
                min_value=1,
                max_value=200,
                value=max(1, int(params.get("max_rounds", DEFAULT_MAX_ROUNDS))),
                step=1,
                key="propagation_max_rounds_%s" % tag,
            )
            base_seed = columns[4].number_input(
                "基础随机种子",
                min_value=0,
                max_value=2_147_483_647,
                value=max(0, int(params.get("base_seed", DEFAULT_BASE_SEED))),
                step=1,
                key="propagation_base_seed_%s" % tag,
            )
            submitted = st.form_submit_button("运行完整模拟")
        if submitted:
            with st.status("正在运行临时独立级联传播模拟（不覆盖正式结果）……", expanded=True) as status:
                try:
                    from src.network_lab.propagation import run_interactive_propagation

                    def report(message: str) -> None:
                        status.update(label=message, state="running")

                    data_root = os.environ.get(
                        "BIGDATA_PROPAGATION_DATA_ROOT", str(framework.PARQUET_ROOT)
                    )
                    assets_root = os.environ.get("BIGDATA_PROPAGATION_ASSETS_ROOT")
                    result = run_interactive_propagation(
                        tag,
                        probability=float(probability),
                        seed_count=int(seed_count),
                        repeats=int(repeats),
                        max_rounds=int(max_rounds),
                        base_seed=int(base_seed),
                        data_root=data_root,
                        assets_root=assets_root,
                        results_root=RESULTS_ROOT,
                        progress=report,
                    )
                except Exception as exc:
                    status.update(label="模拟失败", state="error", expanded=True)
                    st.error(
                        "无法完成独立级联传播模拟：%s: %s"
                        % (type(exc).__name__, exc)
                    )
                    st.caption(
                        "请先在本机生成 Parquet 输入及 PageRank、k-core、社区归属分析层资产；"
                        "缺失资产时不会用度数冒充 PageRank 或核心数，正式结果保持不变。"
                    )
                else:
                    status.update(label="临时模拟已完成（未覆盖正式结果）", state="complete", expanded=False)
                    st.session_state["propagation_interactive_%s" % tag] = result
                    st.session_state["propagation_flash_%s" % tag] = (
                        "已完成交互临时重跑，不覆盖正式结果；重复 %d 次，种子 K=%d。"
                        % (int(repeats), int(seed_count))
                    )
                    st.rerun()


def render(dataset: str) -> None:
    """D 公共导航入口：dataset ∈ {facebook, livejournal}。"""
    tag = DATASET_TAGS.get(dataset)
    if tag is None:
        ui.empty_state("dataset=%s" % dataset)
        return
    dataset_name = DATASET_NAMES[dataset]
    st.subheader("独立级联传播模拟 · %s" % dataset_name)
    st.warning("独立级联传播模拟：本页是算法模拟，不是平台真实历史转发。")
    flash_key = "propagation_flash_%s" % tag
    if st.session_state.get(flash_key):
        st.success(st.session_state.pop(flash_key))

    official_summary = load_summary(tag)
    interactive_key = "propagation_interactive_%s" % tag
    interactive = st.session_state.get(interactive_key)
    if official_summary is None and interactive is None:
        ui.empty_state("results/propagation/%s_summary.json" % tag)
        return
    if interactive is not None:
        summary = interactive.summary
        strategies = interactive.strategies
        curves = interactive.curves
        targets = interactive.targets
        overlap = interactive.overlap
        seeds = interactive.seeds
        is_interactive = True
    else:
        summary = official_summary
        strategies = load_result_csv(tag, "strategies")
        curves = load_result_csv(tag, "curves")
        targets = load_result_csv(tag, "targets")
        overlap = load_result_csv(tag, "overlap")
        seeds = load_result_csv(tag, "seeds")
        is_interactive = False

    if is_interactive:
        st.info(
            "当前展示：本次交互重跑（临时结果，仅保存在当前会话，不覆盖已提交的正式结果）。"
        )
        if st.button("恢复显示正式结果", key="propagation_restore_%s" % tag):
            st.session_state.pop(interactive_key, None)
            st.rerun()
    else:
        st.caption("当前展示：已提交的正式结果（只读）；页面重跑不会覆盖这些文件。")

    degree_metric = (
        summary.get("parameters", {}).get("degree_seed_metric")
        or ("out_degree" if (summary.get("scope") or {}).get("graph_type") == "directed" else "projected_degree")
    )

    _render_parameters(summary, strategies)
    _render_provenance(summary)
    _render_strategy_table(strategies)
    _render_run_form(tag, summary)

    views = ["传播曲线", "最终覆盖", "目标轮次", "种子效率", "覆盖重叠", "种子明细"]
    view = st.radio(
        "展示视图",
        options=views,
        horizontal=True,
        label_visibility="collapsed",
        key="propagation_view_%s" % tag,
    )
    if view == "传播曲线":
        if curves.empty:
            ui.empty_state("results/propagation/%s_curves.csv" % tag)
        else:
            st.plotly_chart(
                build_coverage_figure(curves), width="stretch", theme=None
            )
            st.caption("曲线来自完整运行；误差线表示不同重复之间的标准差（ddof=1）。")
    elif view == "最终覆盖":
        if strategies.empty:
            ui.empty_state("results/propagation/%s_strategies.csv" % tag)
        else:
            st.plotly_chart(
                build_final_coverage_figure(strategies), width="stretch", theme=None
            )
            _render_strategy_table(strategies)
    elif view == "目标轮次":
        if targets.empty:
            ui.empty_state("results/propagation/%s_targets.csv" % tag)
        else:
            st.dataframe(
                build_target_table(targets), hide_index=True, width="stretch"
            )
            st.caption("未达到目标覆盖率的策略明确显示“未达到”。")
    elif view == "种子效率":
        if strategies.empty:
            ui.empty_state("results/propagation/%s_strategies.csv" % tag)
        else:
            st.plotly_chart(
                build_seed_efficiency_figure(strategies), width="stretch", theme=None
            )
            st.caption("每种子新增覆盖 =（最终覆盖节点数 - 种子数）/ 种子数。")
    elif view == "覆盖重叠":
        if overlap.empty:
            ui.empty_state("results/propagation/%s_overlap.csv" % tag)
        else:
            st.plotly_chart(
                build_overlap_heatmap(overlap), width="stretch", theme=None
            )
            st.caption("数值为同一重复下不同策略最终覆盖集合的平均 Jaccard 重叠。")
    else:
        if seeds.empty:
            ui.empty_state("results/propagation/%s_seeds.csv" % tag)
        else:
            strategy = st.radio(
                "选择策略",
                options=list(STRATEGIES),
                format_func=lambda value: STRATEGY_LABELS[value],
                horizontal=True,
                key="propagation_detail_strategy_%s" % tag,
            )
            available_sets = list(
                seeds[seeds["strategy"] == strategy]["seed_set"].drop_duplicates()
            )
            if strategy == "random":
                seed_set = st.selectbox(
                    "随机种子集合",
                    options=available_sets,
                    key="propagation_detail_seed_set_%s" % tag,
                )
            else:
                seed_set = "fixed"
            detail = _seed_detail_table(seeds, strategy, seed_set, degree_metric)
            if detail.empty:
                ui.empty_state("results/propagation/%s_seeds.csv" % tag)
            else:
                st.dataframe(detail, hide_index=True, width="stretch")
                st.caption(
                    "节点指标来自分析层：Facebook 度数为无向度；LiveJournal 播撒方向使用出度，"
                    "k-core 为无向投影。"
                )

    if is_interactive:
        st.caption(
            "当前展示为本次会话的交互临时结果，未写入 results/propagation/；正式结果文件保持不变。"
        )
    else:
        ui.source_caption(
            [
                "results/propagation/%s_summary.json" % tag,
                "results/propagation/%s_curves.csv" % tag,
                "results/propagation/%s_overlap.csv" % tag,
            ]
        )
