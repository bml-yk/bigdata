# -*- coding: utf-8 -*-
"""D 页面：模块 6 Spark 优化实验室。

只读取 results/spark_lab/ 中由正式运行器生成的汇总、原始重复记录和 Event Log
解析证据。页面不在浏览器内启动 Spark，也不把静态示例冒充真实运行结果。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_ui as ui
from src.network_lab import framework


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPARK_LAB_DIR = PROJECT_ROOT / "results" / "spark_lab"
SUMMARY_FILE = "facebook_summary.json"
RUNS_FILE = "facebook_runs.csv"
AGGREGATES_FILE = "facebook_aggregates.csv"
COMPARISONS_FILE = "facebook_comparisons.csv"

GROUP_LABELS = {
    "shuffle_partitions": "Shuffle 分区数",
    "aqe": "AQE 开关",
    "join_strategy": "Join 策略",
    "cache": "Cache 复用",
    "checkpoint": "Checkpoint 物化",
    "skew": "合成键倾斜",
    "parallelism": "运行并行度",
}


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_bytes(value) -> str:
    number = _finite(value)
    if number is None:
        return ui.MISSING_TEXT
    for unit, scale in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if abs(number) >= scale:
            return f"{number / scale:,.2f} {unit}"
    return f"{number:,.0f} B"


def _format_ms(value) -> str:
    number = _finite(value)
    if number is None:
        return ui.MISSING_TEXT
    if abs(number) >= 1000:
        return f"{number / 1000:,.2f} s"
    return f"{number:,.1f} ms"


def _format_seconds(value) -> str:
    number = _finite(value)
    return ui.MISSING_TEXT if number is None else f"{number:.3f} s"


def _format_signed_percent(value) -> str:
    number = _finite(value)
    if number is None:
        return ui.MISSING_TEXT
    return f"{number:+.1f}%"


def _load_summary() -> dict | None:
    path = SPARK_LAB_DIR / SUMMARY_FILE
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or payload.get("module") != "spark_lab":
            return None
        if payload.get("tag") != "facebook":
            return None
        framework.validate_result_envelope(payload)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return payload


def _load_csv(filename: str) -> pd.DataFrame:
    path = SPARK_LAB_DIR / filename
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def _selected_comparison(
    comparisons: pd.DataFrame,
    group: str,
    baseline: str,
    target: str,
) -> dict | None:
    if comparisons.empty:
        return None
    match = comparisons[
        (comparisons["group"] == group)
        & (comparisons["baseline_config"] == baseline)
        & (comparisons["comparison_config"] == target)
    ]
    return None if match.empty else match.iloc[0].to_dict()


def _render_timing_chart(
    group_rows: pd.DataFrame,
    baseline: str,
    target: str,
    group: str,
) -> None:
    frame = group_rows.copy()
    frame["median"] = pd.to_numeric(frame["median_runtime_seconds"], errors="coerce")
    frame["std"] = pd.to_numeric(frame["runtime_std_seconds"], errors="coerce").fillna(0)
    colors = []
    for config_id in frame["config_id"]:
        if config_id == target:
            colors.append("#fbbf24")
        elif config_id == baseline:
            colors.append("#22d3ee")
        else:
            colors.append("#64748b")
    figure = go.Figure(
        go.Bar(
            x=frame["label"],
            y=frame["median"],
            error_y={"type": "data", "array": frame["std"], "visible": True},
            marker={"color": colors},
            text=[_format_seconds(value) for value in frame["median"]],
            textposition="outside",
            hovertemplate="%{x}<br>正式运行中位耗时：%{y:.3f} s<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"{GROUP_LABELS.get(group, group)}：各配置中位耗时（误差线为总体标准差）",
        yaxis_title="正式运行中位耗时（秒）",
        xaxis_title="",
        showlegend=False,
    )
    ui.style_figure(figure, height=390)
    ui.render_plotly(figure)


def _comparison_table(row: dict) -> pd.DataFrame:
    metrics = [
        ("中位耗时", "median_seconds", _format_seconds),
        ("Shuffle 写", "shuffle_write_bytes", _format_bytes),
        ("Shuffle 读", "shuffle_read_bytes", _format_bytes),
        ("内存 Spill", "memory_spill_bytes", _format_bytes),
        ("磁盘 Spill", "disk_spill_bytes", _format_bytes),
        ("GC 时间", "gc_time_ms", _format_ms),
        ("任务 P95", "task_p95_ms", _format_ms),
        ("最慢代表阶段", "slowest_stage", lambda value: str(value or ui.MISSING_TEXT)),
    ]
    records = []
    for label, suffix, formatter in metrics:
        records.append(
            {
                "指标": label,
                "基线配置": formatter(row.get(f"baseline_{suffix}")),
                "对比配置": formatter(row.get(f"comparison_{suffix}")),
            }
        )
    return pd.DataFrame(records)


def _raw_table(frame: pd.DataFrame, config_ids: list[str]) -> pd.DataFrame:
    selected = frame[
        frame["config_id"].isin(config_ids) & (frame["phase"] == "formal")
    ].copy()
    if selected.empty:
        return selected
    keep = [
        "config_label",
        "repeat",
        "status",
        "runtime_seconds",
        "shuffle_read_bytes",
        "shuffle_write_bytes",
        "memory_spill_bytes",
        "disk_spill_bytes",
        "gc_time_ms",
        "task_p50_ms",
        "task_p95_ms",
        "task_max_ms",
        "slowest_stage_name",
        "slowest_stage_duration_ms",
        "output_signature",
        "event_log_sha256",
    ]
    selected = selected[[column for column in keep if column in selected.columns]]
    selected["runtime_seconds"] = selected["runtime_seconds"].map(_format_seconds)
    for column in ("shuffle_read_bytes", "shuffle_write_bytes", "memory_spill_bytes", "disk_spill_bytes"):
        selected[column] = selected[column].map(_format_bytes)
    for column in ("gc_time_ms", "task_p50_ms", "task_p95_ms", "task_max_ms", "slowest_stage_duration_ms"):
        selected[column] = selected[column].map(_format_ms)
    selected["output_signature"] = selected["output_signature"].astype(str).str.slice(0, 12)
    selected["event_log_sha256"] = selected["event_log_sha256"].astype(str).str.slice(0, 12)
    return selected.rename(
        columns={
            "config_label": "配置",
            "repeat": "重复",
            "status": "状态",
            "runtime_seconds": "耗时",
            "shuffle_read_bytes": "Shuffle 读",
            "shuffle_write_bytes": "Shuffle 写",
            "memory_spill_bytes": "内存 Spill",
            "disk_spill_bytes": "磁盘 Spill",
            "gc_time_ms": "GC",
            "task_p50_ms": "任务 P50",
            "task_p95_ms": "任务 P95",
            "task_max_ms": "任务 Max",
            "slowest_stage_name": "最慢阶段",
            "slowest_stage_duration_ms": "最慢阶段耗时",
            "output_signature": "输出校验（前12位）",
            "event_log_sha256": "Event Log SHA（前12位）",
        }
    )


def _aggregate_table(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "group",
        "label",
        "formal_runs",
        "successful_runs",
        "median_runtime_seconds",
        "runtime_std_seconds",
        "median_shuffle_write_bytes",
        "median_memory_spill_bytes",
        "median_disk_spill_bytes",
        "median_gc_time_ms",
        "median_task_p95_ms",
        "representative_slowest_stage",
        "unique_output_signatures",
    ]
    result = frame[[column for column in keep if column in frame.columns]].copy()
    result["group"] = result["group"].map(lambda value: GROUP_LABELS.get(value, value))
    result["median_runtime_seconds"] = result["median_runtime_seconds"].map(_format_seconds)
    result["runtime_std_seconds"] = result["runtime_std_seconds"].map(_format_seconds)
    for column in ("median_shuffle_write_bytes", "median_memory_spill_bytes", "median_disk_spill_bytes"):
        result[column] = result[column].map(_format_bytes)
    for column in ("median_gc_time_ms", "median_task_p95_ms"):
        result[column] = result[column].map(_format_ms)
    return result.rename(
        columns={
            "group": "因素组",
            "label": "配置",
            "formal_runs": "正式次数",
            "successful_runs": "成功次数",
            "median_runtime_seconds": "中位耗时",
            "runtime_std_seconds": "标准差",
            "median_shuffle_write_bytes": "Shuffle 写中位数",
            "median_memory_spill_bytes": "内存 Spill 中位数",
            "median_disk_spill_bytes": "磁盘 Spill 中位数",
            "median_gc_time_ms": "GC 中位数",
            "median_task_p95_ms": "任务 P95 中位数",
            "representative_slowest_stage": "代表运行最慢阶段",
            "unique_output_signatures": "输出校验值数",
        }
    )


def render(dataset: str) -> None:
    """公共入口；实验室使用固定 Facebook 基准，与左侧社交结构数据集独立。"""
    summary = _load_summary()
    if summary is None:
        ui.empty_state(
            "results/spark_lab/facebook_summary.json",
            message="暂无结果：Spark 优化实验室结果尚未生成",
        )
        return
    runs = _load_csv(RUNS_FILE)
    aggregates = _load_csv(AGGREGATES_FILE)
    comparisons = _load_csv(COMPARISONS_FILE)
    if runs.empty or aggregates.empty or comparisons.empty:
        ui.empty_state(
            [
                "results/spark_lab/facebook_runs.csv",
                "results/spark_lab/facebook_aggregates.csv",
                "results/spark_lab/facebook_comparisons.csv",
            ],
            message="暂无结果：Spark 实验室原始重复记录或汇总证据不完整",
        )
        return
    required_runs = {
        "group",
        "config_id",
        "phase",
        "status",
        "runtime_seconds",
        "output_signature",
        "event_log_sha256",
    }
    required_aggregates = {
        "group",
        "config_id",
        "label",
        "median_runtime_seconds",
        "all_success",
    }
    required_comparisons = {
        "group",
        "baseline_config",
        "comparison_config",
        "result_consistent",
    }
    if not (
        required_runs.issubset(runs.columns)
        and required_aggregates.issubset(aggregates.columns)
        and required_comparisons.issubset(comparisons.columns)
    ):
        ui.empty_state(
            [
                "results/spark_lab/facebook_runs.csv",
                "results/spark_lab/facebook_aggregates.csv",
                "results/spark_lab/facebook_comparisons.csv",
            ],
            message="暂无结果：Spark 实验室结果文件缺列，已关闭式停止展示",
        )
        return

    params = summary.get("parameters") or {}
    environment = (summary.get("result") or {}).get("environment") or {}
    checks = (summary.get("result") or {}).get("checks") or {}
    ui.page_heading("Spark 优化实验室")
    ui.scope_line(
        "固定 Facebook 全量无向关系表上的受控 Spark 作业 + 明确标注的合成倾斜对照；"
        "每档预热 %s 次、正式运行 %s 次并报告中位数。本页是平台性能实验，"
        "不属于左侧切换数据集的社交结构指标。"
        % (ui.format_integer(params.get("warmup_runs")), ui.format_integer(params.get("repeats")))
    )
    if summary.get("status") == "success" and all(checks.values()):
        st.success("实验门禁：七个因素组、重复运行、业务输出一致性和 Event Log 证据均通过")
    else:
        st.warning("实验状态：部分检查未通过，请查看失败记录与门禁结果")

    formal = runs[runs["phase"] == "formal"]
    failed_formal = int((formal["status"] != "success").sum())
    median_values = pd.to_numeric(aggregates["median_runtime_seconds"], errors="coerce").dropna()
    if not median_values.empty:
        fastest_index = int(median_values.idxmin())
        fastest_label = str(aggregates.loc[fastest_index, "label"])
        fastest_seconds = float(median_values.loc[fastest_index])
    else:
        fastest_label = ui.MISSING_TEXT
        fastest_seconds = None
    cards = st.columns(5)
    cards[0].metric("因素组", ui.format_integer(len(aggregates["group"].unique())))
    cards[1].metric("受控配置", ui.format_integer(len(aggregates)))
    cards[2].metric("正式运行", ui.format_integer(len(formal)))
    cards[3].metric("失败 / 超时", ui.format_integer(failed_formal))
    cards[4].metric("最快中位耗时", _format_seconds(fastest_seconds))
    if fastest_seconds is not None:
        st.caption(f"全矩阵当前最快配置：{fastest_label}（{_format_seconds(fastest_seconds)}）。")
    with st.expander("查看数据口径与计算参数", expanded=False):
        st.caption(
            "环境：Spark %s｜Java %s｜Python %s｜逻辑 CPU %s｜每档预热 %s 次、正式 %s 次｜"
            "配置逐个独占运行，不与模块 2、3 的大任务并行。"
            % (
                environment.get("spark_version", ui.MISSING_TEXT),
                environment.get("java_version", ui.MISSING_TEXT),
                environment.get("python_version", ui.MISSING_TEXT),
                ui.format_integer(environment.get("logical_cpu_count")),
                ui.format_integer(params.get("warmup_runs")),
                ui.format_integer(params.get("repeats")),
            )
        )

    group_ids = [item["group"] for item in (summary.get("result") or {}).get("experiment_groups") or []]
    if not group_ids:
        group_ids = list(aggregates["group"].drop_duplicates())
    selectors = st.columns([1, 1, 1])
    group = selectors[0].selectbox(
        "实验因素组",
        group_ids,
        format_func=lambda value: GROUP_LABELS.get(value, value),
        key=f"spark_lab_group_{dataset}",
    )
    group_meta = next(
        (
            item
            for item in (summary.get("result") or {}).get("experiment_groups") or []
            if item.get("group") == group
        ),
        {},
    )
    group_rows = aggregates[aggregates["group"] == group].reset_index(drop=True)
    config_ids = list(group_rows["config_id"])
    baseline_id = group_meta.get("baseline_config") or next(
        group_rows.loc[group_rows["is_baseline"].map(_truthy), "config_id"],
        config_ids[0],
    )
    labels = dict(zip(group_rows["config_id"], group_rows["label"]))
    baseline = selectors[1].selectbox(
        "基线配置",
        config_ids,
        index=config_ids.index(baseline_id) if baseline_id in config_ids else 0,
        format_func=lambda value: labels.get(value, value),
        key=f"spark_lab_baseline_{dataset}",
    )
    candidate_options = [item for item in config_ids if item != baseline]
    preferred_target = (
        group_meta.get("configs", [None, None])[-1]
        if baseline_id == baseline and len(group_meta.get("configs", [])) > 1
        else candidate_options[0]
    )
    if preferred_target not in candidate_options:
        preferred_target = candidate_options[0]
    target = selectors[2].selectbox(
        "对比配置",
        candidate_options,
        index=candidate_options.index(preferred_target),
        format_func=lambda value: labels.get(value, value),
        key=f"spark_lab_target_{dataset}",
    )
    st.caption(group_meta.get("description", ""))

    comparison = _selected_comparison(comparisons, group, baseline, target)
    if comparison is None:
        st.info("该配置组合的比较证据尚未生成。")
    else:
        metric_columns = st.columns(4)
        metric_columns[0].metric("基线中位耗时", _format_seconds(comparison.get("baseline_median_seconds")))
        metric_columns[1].metric("对比中位耗时", _format_seconds(comparison.get("comparison_median_seconds")))
        metric_columns[2].metric("相对变化", _format_signed_percent(comparison.get("delta_percent")))
        metric_columns[3].metric(
            "业务输出一致",
            "通过" if _truthy(comparison.get("result_consistent")) else "未通过",
        )
        if _truthy(comparison.get("result_consistent")):
            st.success(str(comparison.get("explanation") or "业务输出一致。"))
        else:
            st.error(str(comparison.get("explanation") or "业务输出不一致。"))
        st.dataframe(_comparison_table(comparison), hide_index=True, width="stretch")

    _render_timing_chart(group_rows, baseline, target, group)

    st.markdown("#### 原始重复运行与 Event Log 证据")
    st.caption(
        "每行对应一次真实正式运行；耗时由运行器测量，Shuffle、Spill、GC、任务分位数、"
        "最慢阶段及 Join/Exchange 证据来自该次 Spark Event Log。预热不纳入中位数。"
    )
    st.dataframe(_raw_table(runs, [baseline, target]), hide_index=True, width="stretch")

    st.markdown("#### 全部配置中位数")
    st.dataframe(_aggregate_table(aggregates), hide_index=True, width="stretch", height=510)

    with st.expander("实验矩阵与单因素控制说明", expanded=False):
        matrix_rows = []
        for item in (summary.get("result") or {}).get("experiment_groups") or []:
            matrix_rows.append(
                {
                    "因素组": GROUP_LABELS.get(item.get("group"), item.get("group")),
                    "唯一改变的因素": item.get("factor"),
                    "档位": "、".join(str(level) for level in item.get("levels") or []),
                    "说明": item.get("description"),
                }
            )
        st.dataframe(pd.DataFrame(matrix_rows), hide_index=True, width="stretch")
        st.caption(
            "同一因素组只有指定因素不同；不参与比较的 AQE、Join、Cache、Checkpoint 与主控并行度保持一致。"
            "图基准每次使用同一清洗输入，并对输出生成 SHA-256 校验；倾斜组只改变合成键分布，"
            "固定总行数和总值并要求最终输出校验一致。"
        )

    st.markdown("**证据边界**")
    for item in summary.get("limitations") or []:
        st.caption("· " + item)
    files = (summary.get("result") or {}).get("files") or {}
    ui.source_caption(
        [
            files.get("summary", "results/spark_lab/facebook_summary.json"),
            files.get("runs", "results/spark_lab/facebook_runs.csv"),
            files.get("aggregates", "results/spark_lab/facebook_aggregates.csv"),
            files.get("comparisons", "results/spark_lab/facebook_comparisons.csv"),
        ]
    )
