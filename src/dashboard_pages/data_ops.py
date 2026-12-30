# -*- coding: utf-8 -*-
"""D 负责的“数据与计算”页面。

只展示数据范围、质量门禁、运行状态和规模性能，不修改算法结果。
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import dashboard_data as data
from src import dashboard_ui as ui


_SCALE_COLUMNS = {"frac", "seconds", "edges_per_sec"}


def _frame(value) -> pd.DataFrame:
    if not isinstance(value, list):
        return pd.DataFrame()
    try:
        return pd.DataFrame(value)
    except (TypeError, ValueError):
        return pd.DataFrame()


def _render_data_status(dataset: str) -> None:
    result = data.load_overview(dataset)
    if result is None:
        if not ui.is_formal_mode():
            st.subheader("数据范围与运行状态")
        ui.empty_state(f"results/{dataset}_warehouse_summary.json")
        return

    st.subheader("数据范围与运行状态")
    warehouse = result["warehouse"]
    base = result["base"]
    graph_type = warehouse.get("graph_type")
    scope_payload = warehouse if warehouse.get("scope") is not None else base
    scope = data.scope_text(
        scope_payload.get("scope"),
        scope_payload.get("sample_frac"),
        scope_payload.get("sample_mode"),
    )

    if graph_type == "directed":
        ui.scope_line(scope + "（有向关注图）")
        columns = st.columns(3)
        columns[0].metric("节点数", ui.format_integer(warehouse.get("nodes")))
        columns[1].metric("边数", ui.format_integer(warehouse.get("edges")))
        columns[2].metric("图类型", ui.GRAPH_TYPES.get(graph_type, ui.MISSING_TEXT))
        degree_columns = st.columns(3)
        degree_columns[0].metric(
            "最大出度",
            ui.format_integer(base.get("max_out_degree", warehouse.get("max_degree"))),
        )
        degree_columns[1].metric(
            "最大入度",
            ui.format_integer(base.get("max_in_degree", warehouse.get("max_in_degree"))),
        )
        degree_columns[2].metric(
            "平均出度",
            ui.format_decimal(base.get("avg_out_degree", warehouse.get("avg_degree"))),
        )
    else:
        ui.scope_line(scope + "（无向好友图，两个端点各计 1 度）")
        columns = st.columns(5)
        columns[0].metric("节点数", ui.format_integer(warehouse.get("nodes")))
        columns[1].metric("边数", ui.format_integer(warehouse.get("edges")))
        columns[2].metric("图类型", ui.GRAPH_TYPES.get(graph_type, ui.MISSING_TEXT))
        columns[3].metric("最大度", ui.format_integer(warehouse.get("max_degree")))
        columns[4].metric("平均度", ui.format_decimal(warehouse.get("avg_degree")))

    updated_at = result.get("updated_at") or "更新时间未知"
    st.success(f"{result['status']}（{updated_at}）")
    ui.source_caption(result["sources"])


def _render_quality() -> None:
    result = data.load_quality_status()
    payload = result["payload"]
    if payload is None:
        if not ui.is_formal_mode():
            st.subheader("数据质量与验收")
        ui.empty_state(result["source"])
        return

    st.subheader("数据质量与验收")
    all_passed = payload.get("all_passed") is True
    passed = payload.get("passed")
    failed = payload.get("failed")
    columns = st.columns(3)
    columns[0].metric("验收状态", "PASS" if all_passed else "FAIL")
    columns[1].metric("通过项", ui.format_integer(passed))
    columns[2].metric("失败项", ui.format_integer(failed))

    if all_passed:
        st.success("全项目质量门禁通过")
    else:
        st.error("全项目质量门禁存在失败项")

    checks = payload.get("checks")
    if isinstance(checks, list) and checks:
        rows = [
            {
                "检查项": item.get("name", ui.MISSING_TEXT),
                "状态": item.get("status", "FAIL"),
                "说明": item.get("detail", ""),
            }
            for item in checks
            if isinstance(item, dict)
        ]
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                height=420,
            )
    ui.source_caption([result["source"]])


def _render_scale_benchmark(frame, source: str) -> None:
    if frame is None or frame.empty or not _SCALE_COLUMNS <= set(frame.columns):
        ui.empty_state(source)
        return

    results = frame.copy()
    for column in _SCALE_COLUMNS:
        results[column] = pd.to_numeric(results[column], errors="coerce")
    results = results.dropna(subset=list(_SCALE_COLUMNS)).sort_values("frac")
    if results.empty:
        ui.empty_state(source)
        return

    st.markdown("**历史对照：count + groupBy 基础作业规模曲线**")
    ui.scope_line(data.frac_range_text(results) + "；运行模式 local[*]（单机多核）")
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
    left.plotly_chart(ui.style_figure(fig, height=340), width="stretch", theme=None)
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
    right.plotly_chart(ui.style_figure(fig, height=340), width="stretch", theme=None)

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
    ui.source_caption([source])


def _render_pagerank(summary_result) -> None:
    if not isinstance(summary_result, dict):
        ui.empty_state("results/livejournal_pagerank_scale_summary.json")
        return
    summary = summary_result.get("summary")
    if summary is None:
        ui.empty_state(summary_result.get("sources"))
        return
    if not isinstance(summary, dict):
        ui.empty_state(summary_result.get("sources"))
        return

    parameters = summary.get("parameters")
    machine = summary.get("machine")
    parameters = parameters if isinstance(parameters, dict) else {}
    machine = machine if isinstance(machine, dict) else {}
    st.subheader("PageRank 性能实验（GraphFrames，正式结果）")
    ui.scope_line(
        "5%–100% 物理哈希分片抽样（100% 为全量）；"
        "并行度对照固定 1% 负载；shuffle 调参固定 10% 负载"
    )
    st.caption(
        "固定参数：max_iter=%s、resetProbability=%s、每档重复 %s 次、"
        "driver 内存 %s、规模曲线 shuffle.partitions=%s；"
        "实际有效并行度 %s（逻辑 CPU %s）。%s"
        % (
            parameters.get("max_iter", ui.MISSING_TEXT),
            parameters.get("reset_probability", ui.MISSING_TEXT),
            parameters.get("repeats", ui.MISSING_TEXT),
            parameters.get("driver_memory", ui.MISSING_TEXT),
            parameters.get("scale_partitions", ui.MISSING_TEXT),
            machine.get("local_star_effective_parallelism", ui.MISSING_TEXT),
            machine.get("logical_cpus", ui.MISSING_TEXT),
            machine.get("note", ""),
        )
    )

    scale = _frame(summary.get("scale"))
    scale_columns = [
        "frac",
        "median_seconds",
        "edges_per_sec",
        "nodes",
        "edges",
        "std_seconds",
        "iqr_seconds",
    ]
    required_scale = set(scale_columns)
    if not scale.empty and required_scale <= set(scale.columns):
        left, right = st.columns(2)
        fig = px.line(
            scale,
            x="frac",
            y="median_seconds",
            markers=True,
            title="规模 vs PageRank 中位耗时（3 次重复）",
            labels={"frac": "抽样比例", "median_seconds": "中位耗时（秒）"},
            color_discrete_sequence=["#38bdf8"],
        )
        fig.update_xaxes(tickformat=".0%")
        left.plotly_chart(ui.style_figure(fig, height=340), width="stretch", theme=None)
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
        right.plotly_chart(ui.style_figure(fig, height=340), width="stretch", theme=None)
        table = scale[scale_columns].copy()
        table["frac"] = table["frac"].map(lambda value: f"{float(value):.0%}")
        table.columns = [
            "比例",
            "中位耗时（秒）",
            "吞吐（边/秒）",
            "节点数",
            "边数",
            "标准差（秒）",
            "IQR（秒）",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    parallel = _frame(summary.get("parallel"))
    parallel_columns = [
        "master",
        "parallelism",
        "median_seconds",
        "speedup_vs_local1",
        "parallel_efficiency",
    ]
    required_parallel = set(parallel_columns)
    if not parallel.empty and required_parallel <= set(parallel.columns):
        st.markdown("**并行度对照（1% 负载，shuffle.partitions=32）**")
        fig = px.bar(
            parallel,
            x="master",
            y="median_seconds",
            title="不同 master 的中位耗时",
            labels={"master": "Spark master", "median_seconds": "中位耗时（秒）"},
            color_discrete_sequence=["#38bdf8"],
        )
        st.plotly_chart(ui.style_figure(fig, height=320), width="stretch", theme=None)
        table = parallel[parallel_columns].copy()
        table.columns = [
            "运行模式",
            "实际并行度",
            "中位耗时（秒）",
            "相对 local[1] 加速比",
            "并行效率",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    shuffle = _frame(summary.get("shuffle"))
    shuffle_columns = [
        "shuffle_partitions",
        "median_seconds",
        "std_seconds",
        "iqr_seconds",
        "edges_per_sec",
    ]
    required_shuffle = set(shuffle_columns)
    if not shuffle.empty and required_shuffle <= set(shuffle.columns):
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
        st.plotly_chart(ui.style_figure(fig, height=320), width="stretch", theme=None)
        table = shuffle[shuffle_columns].copy()
        table.columns = [
            "shuffle 分区数",
            "中位耗时（秒）",
            "标准差（秒）",
            "IQR（秒）",
            "吞吐（边/秒）",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    conclusions = summary.get("conclusions")
    if isinstance(conclusions, list):
        for conclusion in conclusions:
            st.caption("结论：" + str(conclusion))
    ui.source_caption(summary_result.get("sources"))


def _render_scale(dataset: str) -> None:
    frame, source = data.load_scale_results(dataset)
    scale_ready = (
        frame is not None
        and not frame.empty
        and _SCALE_COLUMNS <= set(frame.columns)
    )
    pagerank_result = (
        data.load_pagerank_results() if dataset == "livejournal" else None
    )
    pagerank_ready = (
        isinstance(pagerank_result, dict)
        and isinstance(pagerank_result.get("summary"), dict)
    )

    if not (scale_ready or pagerank_ready):
        if not ui.is_formal_mode():
            st.subheader("规模与性能")
            _render_scale_benchmark(frame, source)
            if dataset == "livejournal":
                _render_pagerank(pagerank_result)
        return

    st.subheader("规模与性能")
    _render_scale_benchmark(frame, source)
    if dataset == "livejournal":
        if scale_ready and pagerank_ready:
            st.divider()
        _render_pagerank(pagerank_result)


def render(dataset: str) -> None:
    """按 D 的统一页面接口渲染“数据与计算”。"""
    if dataset not in ui.DATASET_NAMES:
        raise ValueError(f"不支持的数据集：{dataset}")

    _render_data_status(dataset)
    if not ui.is_formal_mode() or data.load_overview(dataset) is not None:
        st.divider()
    _render_quality()
    if not ui.is_formal_mode() or data.load_quality_status()["payload"] is not None:
        st.divider()
    _render_scale(dataset)
