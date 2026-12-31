# -*- coding: utf-8 -*-
"""A page: 模块 7 增量图更新与故障恢复（合成事件实验）。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import dashboard_ui as ui
from src.streaming import page_interface


def _reconciliation_label(reconciliation: dict) -> str:
    status = reconciliation.get("status")
    completeness = reconciliation.get("completeness")
    if status == "PASS" and completeness == "complete":
        return "对账通过"
    if completeness == "incomplete":
        return "进行中/未完成"
    return "对账未通过"


def _format_table_value(value) -> str:
    if value is None:
        return "未计算"
    if isinstance(value, str) and len(value) > 20:
        return value[:16] + "…"
    return str(value)


def _render_fault_groups(fault_scenarios: dict) -> None:
    groups = fault_scenarios.get("fault_groups") or []
    rows = []
    for group in groups:
        counts = group.get("status_counts") or {}
        rows.append(
            {
                "故障类别": group.get("label") or group.get("category"),
                "事件数": group.get("event_count"),
                "实际状态分布": "，".join(
                    f"{status}={count}" for status, count in sorted(counts.items())
                ),
                "预期全部命中": "是" if group.get("expected_all_matched") else "否",
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _render_reconciliation(reconciliation: dict) -> None:
    rows = []
    for item in reconciliation.get("items") or []:
        rows.append(
            {
                "对账项": item.get("label") or item.get("field"),
                "流式状态": _format_table_value(item.get("stream")),
                "批处理基准": _format_table_value(item.get("batch")),
                "差异": _format_table_value(item.get("difference")),
                "状态": item.get("status"),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render(dataset: str) -> None:
    payload = page_interface.load_page_payload(dataset)
    if payload is None:
        if dataset == "facebook":
            ui.page_heading("模块 7：增量图更新与故障恢复")
            ui.scope_line("LiveJournal 1% 边抽样 · 合成事件实验")
            st.info(
                "增量图更新与故障恢复使用 LiveJournal 1% 边抽样的受控实例。"
                "当前选择了 Facebook，请切换到 LiveJournal 查看。"
            )
            return
        ui.empty_state(
            source=list(page_interface.SOURCE_FILES),
            message="暂无结果",
        )
        return

    summary = payload["summary"]
    reconciliation = payload["reconciliation"]
    fault_scenarios = payload["fault_scenarios"]
    metrics = summary.get("stream_metrics") or {}
    fault_stats = summary.get("fault_injection") or {}
    checkpoint = summary.get("checkpoint") or {}

    ui.page_heading("模块 7：增量图更新与故障恢复")
    st.markdown(
        "**合成事件实验**：本页展示关系新增/删除模拟事件的版本合并、"
        "Checkpoint 重启恢复与流批对账结果，不代表真实历史关系变化。"
    )
    ui.scope_line(
        "LiveJournal 1% 边抽样（livejournal_e1）的受控实例子图 · 有向关系事件"
    )

    columns = st.columns(6)
    columns[0].metric("实验状态", str(summary.get("status")))
    columns[1].metric("有效边数", ui.format_integer(metrics.get("active_edges")))
    columns[2].metric("节点数", ui.format_integer(metrics.get("node_count")))
    columns[3].metric("互惠关系数", ui.format_integer(metrics.get("reciprocal_pairs")))
    columns[4].metric(
        "总差异数",
        ui.format_integer(reconciliation.get("total_differences")),
    )
    columns[5].metric("对账状态", _reconciliation_label(reconciliation))

    st.markdown("#### 故障注入结果")
    fault_columns = st.columns(6)
    fault_columns[0].metric("注入事件", ui.format_integer(fault_stats.get("total_injected")))
    fault_columns[1].metric("接受事件", ui.format_integer(fault_stats.get("accepted_events")))
    fault_columns[2].metric("重复事件", ui.format_integer(fault_stats.get("duplicate_events")))
    fault_columns[3].metric("过期事件", ui.format_integer(fault_stats.get("stale_events")))
    fault_columns[4].metric("非法事件", ui.format_integer(fault_stats.get("invalid_events")))
    fault_columns[5].metric("版本冲突", ui.format_integer(fault_stats.get("version_conflict_events")))
    st.caption(
        "故障覆盖标为 PASS 表示所有注入场景的实际结果与预期一致；"
        "非法事件包含有意构造的缺失字段、错误端点和 is_synthetic=false 负例。"
    )
    _render_fault_groups(fault_scenarios)

    kafka_info = summary.get("kafka") or {}
    replay_info = summary.get("offset_replay") or {}
    st.markdown("#### Kafka 接入与位点重放")
    kafka_columns = st.columns(4)
    kafka_columns[0].metric(
        "Kafka 接入",
        "真实 broker" if kafka_info.get("broker_used") else "离线回退",
    )
    kafka_columns[1].metric(
        "Kafka 位点重放",
        "已验证" if replay_info.get("verified") else "未验证",
    )
    kafka_columns[2].metric(
        "重放事件数",
        ui.format_integer(replay_info.get("records")),
    )
    kafka_columns[3].metric(
        "Topic 分区数",
        ui.format_integer(kafka_info.get("partitions")),
    )
    if kafka_info.get("broker_used"):
        st.caption(
            f"Kafka broker：{kafka_info.get('bootstrap_servers')} · "
            f"topic：{kafka_info.get('topic')} · 分区键：dataset|src|dst · "
            f"Spark source：{((summary.get('streaming') or {}).get('spark') or {}).get('source')}。"
            "重放从各分区 offset 0 显式 seek 读取，不使用自动提交。"
        )
    else:
        st.caption(
            "当前为离线文件 Topic 回退模式，未连接真实 Kafka broker；"
            "正式结果需使用 --source kafka 运行。"
        )

    st.markdown("#### Checkpoint 与重启恢复")
    checkpoint_columns = st.columns(4)
    checkpoint_columns[0].metric(
        "本地 Checkpoint 恢复",
        "已验证" if checkpoint.get("local_verified") else "未验证",
    )
    checkpoint_columns[1].metric(
        "Spark 重启恢复",
        "已验证" if checkpoint.get("spark_restart_verified") else "未验证",
    )
    checkpoint_columns[2].metric(
        "重启前有效边数",
        ui.format_integer(
            (checkpoint.get("before_restart_metrics") or {}).get("active_edges")
        ),
    )
    checkpoint_columns[3].metric(
        "重启后有效边数",
        ui.format_integer(
            (checkpoint.get("after_restart_metrics") or {}).get("active_edges")
        ),
    )
    commit_window = checkpoint.get("commit_window") or {}
    st.caption(
        "Checkpoint 结构：manifest.json（sha256、state_digest、batch_id）+ "
        "state.json.gz（完整边状态、去重集合、processed_kafka_offsets 已处理位点账本与计数）；"
        f"已处理 Kafka offset 账本 {checkpoint.get('processed_kafka_offsets_count')} 条；"
        f"提交窗口（状态快照已保存但 Spark 未提交 offset）幂等验证："
        f"{'已验证' if commit_window.get('verified') else '未验证'}。"
    )

    st.markdown("#### 当前边状态与批处理基准差异")
    _render_reconciliation(reconciliation)
    st.caption(
        f"对账来源：{reconciliation.get('stream_source')} vs "
        f"{reconciliation.get('batch_source')}；完整性："
        f"{reconciliation.get('completeness')}。"
    )

    st.markdown("#### 事件流状态与注入控制（测试）")
    injection_status = page_interface.injection_service.get_status(summary)
    service_available = bool(injection_status.get("available"))
    if service_available:
        st.caption(
            "事件流服务状态：Kafka 测试注入通道可用（测试写操作，仅写入独立演示 topic，"
            "不修改正式实验结果）；日志账本与页面回显仅用于合成事件实验。"
        )
    else:
        st.caption(
            f"事件流服务状态：不可用（{injection_status.get('message') or '未知原因'}）；"
            "核心大屏仍可正常打开，注入按钮保持禁用。"
        )
    group_labels = [
        group.get("label") or group.get("category")
        for group in (fault_scenarios.get("fault_groups") or [])
    ]
    selected_label = None
    if group_labels:
        selected_label = st.selectbox(
            "模拟故障类型",
            options=group_labels,
            key=f"module7_fault_type_{dataset}",
        )
    last_injection = page_interface.injection_service.read_last_injection()
    if last_injection:
        st.caption(
            "最近一次页面注入："
            f"{last_injection.get('label') or last_injection.get('fault_type')} · "
            f"topic={last_injection.get('topic')} · "
            f"写入 {last_injection.get('published_count', 0)} 条 · "
            f"结果={'成功' if last_injection.get('ok') else '失败'} · "
            f"时间={last_injection.get('injected_at')}"
        )
    clicked = st.button(
        "注入模拟事件（测试）",
        disabled=not service_available,
        key=f"module7_inject_button_{dataset}",
    )
    if clicked:
        if not service_available:
            st.warning("Kafka 测试注入通道不可用，未写入任何事件。")
        else:
            result = page_interface.injection_service.inject_fault_event(
                selected_label,
                summary=summary,
            )
            if result.get("ok"):
                st.success(
                    f"已向 Kafka 演示 topic {result.get('topic')} 注入 "
                    f"{result.get('published_count')} 条合成测试事件。"
                )
                for record in result.get("records") or []:
                    st.caption(
                        f"event_id={record.get('event_id')} · "
                        f"operation={record.get('operation')} · "
                        f"version={record.get('version')} · "
                        f"partition={record.get('partition')} · "
                        f"offset={record.get('offset')} · "
                        f"is_synthetic={record.get('is_synthetic')}"
                    )
            else:
                st.warning(
                    f"测试事件注入失败：{result.get('error') or '未知错误'}"
                )
    st.caption(
        "注入按钮仅在 Kafka broker 可达且未设置 MODULE7_DISABLE_INJECTION 时启用；"
        "写入事件固定为合成测试事件。"
    )
    st.caption(
        "重跑实验：.venv\\Scripts\\python.exe -m src.streaming.pipeline "
        "--with-spark --source kafka --bootstrap-server 127.0.0.1:9092"
    )

    top_rows = page_interface.load_top_degree_rows()
    if top_rows:
        with st.expander("增量后总度数前 10 节点"):
            frame = pd.DataFrame(
                [
                    {
                        "节点 ID": row["node_id"],
                        "固定社区": row["community_id"],
                        "入度": row["in_degree"],
                        "出度": row["out_degree"],
                        "总度数": row["total_degree"],
                    }
                    for row in top_rows
                ]
            )
            st.dataframe(frame, hide_index=True, use_container_width=True)

    ui.source_caption(payload["sources"])
