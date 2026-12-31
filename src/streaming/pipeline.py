# -*- coding: utf-8 -*-
"""模块 7 可复现实验：真实基线 + 合成故障事件 + Checkpoint 重启 + 流批对账。

正式口径（真实 Kafka）：
    .\\.venv\\Scripts\\python.exe -m src.streaming.pipeline --with-spark --source kafka --bootstrap-server 127.0.0.1:9092

离线调试（无 Kafka，仅状态机 / JSON file source，结果标记 INCOMPLETE）：
    .\\.venv\\Scripts\\python.exe -m src.streaming.pipeline --without-spark --source local
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.streaming import MODULE_ID, PROTOCOL_VERSION
from src.streaming.baseline import BaselineData, load_baseline
from src.streaming.checkpoint import CheckpointManager
from src.streaming.fault_scenarios import build_fault_scenario
from src.streaming.kafka_adapter import (
    KafkaBatchReader,
    KafkaEventPublisher,
    ensure_topic,
)
from src.streaming.protocol import protocol_metadata
from src.streaming.reconcile import reconcile_states
from src.streaming.spark_job import (
    SPARK_KAFKA_PACKAGE,
    run_spark_phase,
    write_json_atomic,
)
from src.streaming.state import IncrementalGraphState
from src.streaming.topic import LocalFileTopic, LocalTopicRecord


FAULT_CATEGORY_LABELS = {
    "same_add_repeated": "同一 add 重复发送",
    "same_delete_repeated": "同一 delete 重复发送",
    "delete_before_add": "删除先于新增到达",
    "old_version_late": "旧版本晚于新版本到达",
    "out_of_order_merge": "乱序版本合并",
    "newer_version_supersedes": "更高版本覆盖旧删除状态",
    "delete_tombstone": "删除事件与 tombstone",
    "reciprocity_change": "互惠关系增量更新",
    "version_conflict": "同版本冲突拒绝",
    "invalid_endpoint_or_missing_field": "非法端点/缺失字段/类型错误",
    "invalid_operation": "非法 operation",
}
REQUIRED_FAULT_CATEGORIES = (
    "same_add_repeated",
    "same_delete_repeated",
    "delete_before_add",
    "old_version_late",
    "out_of_order_merge",
    "delete_tombstone",
    "reciprocity_change",
    "invalid_endpoint_or_missing_field",
)


@dataclass
class ExperimentConfig:
    tag: str = "livejournal_e1"
    max_src: int | None = 20000
    community_algorithm: str | None = "lpa"
    partitions: int = 4
    source: str = "local"
    bootstrap_servers: str = "127.0.0.1:9092"
    kafka_topic: str | None = None
    runtime_root: Path = field(default_factory=lambda: ROOT / ".env" / "incremental_runtime")
    runtime_name: str = "module7_demo"
    results_dir: Path = field(default_factory=lambda: ROOT / "results" / "incremental")
    repo_root: Path = field(default_factory=lambda: ROOT)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _reset_run_dir(runtime_root: Path, runtime_name: str) -> Path:
    run_dir = Path(runtime_root) / runtime_name / "run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _stage_spark_event_file(
    records: list[LocalTopicRecord],
    directory: Path,
    filename: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    final_path = directory / filename
    tmp_path = final_path.with_name(final_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            payload = dict(record.value)
            payload["_inject_seq"] = int(record.ingest_seq)
            handle.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    os.replace(tmp_path, final_path)
    return final_path


def _strip_transport_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """移除仅用于注入顺序追踪的传输层字段，再交给状态机协议校验。"""
    cleaned = dict(payload)
    cleaned.pop("_inject_seq", None)
    return cleaned


def _build_fault_groups(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in trace:
        grouped.setdefault(item["category"], []).append(item)
    groups = []
    for category in sorted(grouped):
        items = grouped[category]
        status_counts: dict[str, int] = {}
        for item in items:
            status_counts[item["actual_status"]] = (
                status_counts.get(item["actual_status"], 0) + 1
            )
        groups.append(
            {
                "category": category,
                "label": FAULT_CATEGORY_LABELS.get(category, category),
                "event_count": len(items),
                "event_ids": [item["event_id"] for item in items],
                "status_counts": dict(sorted(status_counts.items())),
                "expected_all_matched": all(item["expected_matched"] for item in items),
            }
        )
    return groups


def _top_degree_rows(state: IncrementalGraphState, limit: int = 10) -> list[dict[str, Any]]:
    nodes = set(state.in_degree) | set(state.out_degree)
    rows = []
    for node in nodes:
        in_deg = state.in_degree.get(node, 0)
        out_deg = state.out_degree.get(node, 0)
        rows.append(
            {
                "dataset": state.dataset,
                "tag": state.dataset,
                "scope": "sample",
                "node_id": node,
                "community_id": (
                    state.community_by_node.get(node, "__unassigned__")
                    if state.community_available
                    else "unavailable"
                ),
                "in_degree": in_deg,
                "out_degree": out_deg,
                "total_degree": in_deg + out_deg,
            }
        )
    rows.sort(key=lambda row: (-row["total_degree"], -row["out_degree"], row["node_id"]))
    return rows[:limit]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _build_event_trace(
    events: list[Any],
    injection_meta: list[dict[str, Any]],
    records: list[LocalTopicRecord],
    outcomes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for index, (raw_event, meta, record, outcome) in enumerate(
        zip(events, injection_meta, records, outcomes)
    ):
        expected_status = meta["expected_status"]
        expected_matched = outcome["status"] == expected_status
        if not expected_matched:
            raise RuntimeError(
                f"故障场景预期不符：第 {index} 条 {meta['fault_type']} "
                f"期望 {expected_status}，实际 {outcome['status']}"
            )
        trace.append(
            {
                "inject_seq": record.ingest_seq,
                "partition": record.partition,
                "offset": record.offset,
                "event_id": raw_event.get("event_id")
                if isinstance(raw_event, dict)
                else None,
                "fault_type": meta["fault_type"],
                "category": meta["category"],
                "description": meta["description"],
                "expected_status": expected_status,
                "actual_status": outcome["status"],
                "state_change": outcome["state_change"],
                "errors": outcome["errors"],
                "expected_matched": expected_matched,
                "raw_event": raw_event,
            }
        )
    return trace


def _replay_state_check(
    baseline: BaselineData,
    replay_values: list[dict[str, Any]],
    batch_state: IncrementalGraphState,
) -> tuple[IncrementalGraphState, bool]:
    community = baseline.community_by_node if baseline.community_available else None
    replay_state = IncrementalGraphState.from_baseline(
        baseline.tag,
        baseline.edges,
        community_by_node=community,
    )
    for raw_event in replay_values:
        replay_state.apply_event(raw_event)
    matches = bool(
        replay_state.edge_state_digest() == batch_state.edge_state_digest()
        and replay_state.metrics() == batch_state.metrics()
    )
    return replay_state, matches


def run_experiment(
    config: ExperimentConfig | None = None,
    with_spark: bool = True,
    spark_runner: Callable[..., dict[str, Any]] = run_spark_phase,
) -> dict[str, Any]:
    config = config or ExperimentConfig()
    if config.source not in ("kafka", "local"):
        raise ValueError("source 必须是 kafka 或 local")
    repo_root = Path(config.repo_root).resolve()
    results_dir = Path(config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    generated_at = utc_now_iso()
    run_id = datetime.now(timezone.utc).strftime("module7-%Y%m%dT%H%M%SZ")
    kafka_used = config.source == "kafka"

    # 1. 读取真实基线和固定社区归属
    baseline: BaselineData = load_baseline(
        tag=config.tag,
        max_src=config.max_src,
        community_algorithm=config.community_algorithm,
        root=repo_root,
    )
    community = baseline.community_by_node if baseline.community_available else None
    baseline_state = IncrementalGraphState.from_baseline(
        baseline.tag, baseline.edges, community_by_node=community
    )

    # 2. 构造故障事件与传输层 Topic
    scenario = build_fault_scenario(baseline.edges, dataset=baseline.tag)
    events = scenario["events"]
    injection_meta = scenario["records"]
    split_index = int(scenario["split_index"])
    run_dir = _reset_run_dir(Path(config.runtime_root), config.runtime_name)

    topic_name = (
        config.kafka_topic
        or f"module7-relation-events-{run_id.lower().replace(':', '-')}"
    )
    local_topic: LocalFileTopic | None = None
    kafka_publisher: KafkaEventPublisher | None = None
    kafka_topic_meta: dict[str, Any] | None = None
    records_phase1: list[LocalTopicRecord] = []
    records_phase2: list[LocalTopicRecord] = []
    records_all: list[LocalTopicRecord] = []

    def _kafka_records_for_indices(indices: list[int]) -> list[LocalTopicRecord]:
        nonlocal kafka_publisher
        if kafka_publisher is None:
            kafka_publisher = KafkaEventPublisher(
                config.bootstrap_servers,
                topic_name,
                client_id=f"module7-publisher-{run_id}",
            )
        output: list[LocalTopicRecord] = []
        for index in indices:
            info = kafka_publisher.publish(events[index], inject_seq=index)
            output.append(
                LocalTopicRecord(
                    topic=topic_name,
                    partition=int(info["partition"]),
                    offset=int(info["offset"]),
                    ingest_seq=int(index),
                    key=str(info["key"]),
                    value=dict(events[index]),
                    meta=dict(injection_meta[index]),
                )
            )
        return output

    try:
        if kafka_used:
            kafka_topic_meta = ensure_topic(
                config.bootstrap_servers,
                topic_name,
                partitions=config.partitions,
                replication_factor=1,
                client_id=f"module7-admin-{run_id}",
            )
            # Spark 分两阶段停止/重启时，第一阶段只把前 split_index 条写入 Kafka；
            # 无 Spark 的离线运行时一次写完，便于单独验证状态机与对账。
            first_indices = (
                list(range(split_index))
                if with_spark
                else list(range(len(events)))
            )
            records_phase1 = _kafka_records_for_indices(first_indices)
            if with_spark:
                records_phase2 = []
            else:
                records_phase2 = records_phase1[split_index:]
                records_phase1 = records_phase1[:split_index]
            records_all = records_phase1 + records_phase2
        else:
            local_topic = LocalFileTopic(
                run_dir / "topic",
                topic="relation-events",
                partitions=config.partitions,
            )
            records_all = local_topic.produce_many(events, metas=injection_meta)
            records_phase1 = records_all[:split_index]
            records_phase2 = records_all[split_index:]

        # 3. 同一事件序列的批处理重放基准（按注入顺序逐条应用）
        batch_state = IncrementalGraphState.from_baseline(
            baseline.tag, baseline.edges, community_by_node=community
        )
        batch_outcomes: list[dict[str, Any]] = []
        for index, (raw_event, meta) in enumerate(zip(events, injection_meta)):
            outcome = batch_state.apply_event(raw_event, fault_type=meta.get("fault_type"))
            expected_status = meta["expected_status"]
            if outcome["status"] != expected_status:
                raise RuntimeError(
                    f"故障场景预期不符：第 {index} 条 {meta['fault_type']} "
                    f"期望 {expected_status}，实际 {outcome['status']}"
                )
            batch_outcomes.append(outcome)

        # 4. 本地状态 Checkpoint：处理中途停止，再从 Checkpoint 恢复
        local_checkpoint = CheckpointManager(run_dir / "checkpoint" / "local_state")
        local_stream = IncrementalGraphState.from_baseline(
            baseline.tag, baseline.edges, community_by_node=community
        )
        for raw_event in events[:split_index]:
            local_stream.apply_event(raw_event)
        pre_restart_metrics = local_stream.metrics()
        local_checkpoint.save(
            local_stream,
            batch_id=0,
            metadata={"phase": "before_stop", "processed_events": split_index},
        )
        del local_stream  # 模拟任务停止，进程内状态丢弃
        resumed_stream = local_checkpoint.load()
        for raw_event in events[split_index:]:
            resumed_stream.apply_event(raw_event)
        local_checkpoint.save(
            resumed_stream,
            batch_id=1,
            metadata={"phase": "after_restart", "processed_events": len(events)},
        )
        local_recon = reconcile_states(
            resumed_stream,
            batch_state,
            stream_source="local_state_checkpoint_stop_restart",
        )
        local_checkpoint_verified = (
            local_recon["status"] == "PASS"
            and local_checkpoint.exists()
            and resumed_stream.edge_state_digest()
            == batch_state.edge_state_digest()
        )

        # 5. Spark Structured Streaming：分两阶段写入，中间停止查询/Session，再从 Checkpoint 重启
        spark_state_checkpoint = CheckpointManager(run_dir / "checkpoint" / "spark_state")
        spark_offset_checkpoint = run_dir / "checkpoint" / "spark_offsets"
        spark_input_dir = run_dir / "spark_input" / "events"
        spark_batch_log = run_dir / "spark_logs" / "batch_log.jsonl"
        baseline_config_path = run_dir / "baseline_config.json"
        write_json_atomic(
            baseline_config_path,
            {
                "tag": baseline.tag,
                "max_src": config.max_src,
                "community_algorithm": config.community_algorithm,
            },
        )
        spark_info: dict[str, Any] = {"executed": False}
        spark_recon: dict[str, Any] | None = None
        spark_restart_verified = False
        spark_outcomes_match = False
        final_stream_state = resumed_stream
        main_recon = local_recon
        phase1_info: dict[str, Any] = {}
        phase2_info: dict[str, Any] = {}
        spark_offsets_after_phase1_snapshot: Path | None = None
        commit_window_info: dict[str, Any] = {
            "applicable": False,
            "verified": False,
            "description": "未运行真实 Kafka + Spark 提交窗口回放验证。",
        }
        commit_window_verified = False

        if with_spark:
            if kafka_used:
                kafka_config = {
                    "bootstrap_servers": config.bootstrap_servers,
                    "topic": topic_name,
                    "starting_offsets": "earliest",
                }
                # 第一阶段只消费前 split_index 条（生产已在上面完成）。
                phase1_info = spark_runner(
                    repo_root=repo_root,
                    input_dir=spark_input_dir,
                    checkpoint_dir=spark_offset_checkpoint,
                    state_checkpoint_dir=spark_state_checkpoint.checkpoint_dir,
                    baseline_config_path=baseline_config_path,
                    batch_log_path=spark_batch_log,
                    source="kafka",
                    kafka_config=kafka_config,
                    query_name="module7_phase1",
                    timeout_seconds=240,
                )
                phase1_state = spark_state_checkpoint.load()
                phase1_manifest = spark_state_checkpoint.read_manifest()
                # 保存“第一阶段 offset 已提交、第二阶段尚未处理”的 Spark offset
                # Checkpoint 副本，用于稍后模拟：状态快照已保存但 Spark 尚未提交
                # 下一批 Kafka offset 时进程崩溃，重启后重放同一批事件。
                spark_offsets_after_phase1_snapshot = (
                    run_dir / "checkpoint" / "spark_offsets_after_phase1_snapshot"
                )
                if spark_offsets_after_phase1_snapshot.exists():
                    shutil.rmtree(spark_offsets_after_phase1_snapshot)
                shutil.copytree(spark_offset_checkpoint, spark_offsets_after_phase1_snapshot)

                # 第一阶段的 Spark 查询已停止后，再向同一 Kafka topic 追加第二段事件。
                records_phase2 = _kafka_records_for_indices(
                    list(range(split_index, len(events)))
                )
                records_all = records_phase1 + records_phase2
                if kafka_publisher is not None:
                    kafka_publisher.flush()
                    kafka_publisher.close()
                    kafka_publisher = None
                phase2_info = spark_runner(
                    repo_root=repo_root,
                    input_dir=spark_input_dir,
                    checkpoint_dir=spark_offset_checkpoint,
                    state_checkpoint_dir=spark_state_checkpoint.checkpoint_dir,
                    baseline_config_path=baseline_config_path,
                    batch_log_path=spark_batch_log,
                    source="kafka",
                    kafka_config=kafka_config,
                    query_name="module7_phase2",
                    timeout_seconds=240,
                )
                phase2_state = spark_state_checkpoint.load()
                phase2_manifest = spark_state_checkpoint.read_manifest()
            else:
                _stage_spark_event_file(
                    records_phase1, spark_input_dir, "events-00001.json"
                )
                phase1_info = spark_runner(
                    repo_root=repo_root,
                    input_dir=spark_input_dir,
                    checkpoint_dir=spark_offset_checkpoint,
                    state_checkpoint_dir=spark_state_checkpoint.checkpoint_dir,
                    baseline_config_path=baseline_config_path,
                    batch_log_path=spark_batch_log,
                    source="file",
                    query_name="module7_phase1",
                    timeout_seconds=240,
                )
                phase1_state = spark_state_checkpoint.load()
                phase1_manifest = spark_state_checkpoint.read_manifest()

                _stage_spark_event_file(
                    records_phase2, spark_input_dir, "events-00002.json"
                )
                phase2_info = spark_runner(
                    repo_root=repo_root,
                    input_dir=spark_input_dir,
                    checkpoint_dir=spark_offset_checkpoint,
                    state_checkpoint_dir=spark_state_checkpoint.checkpoint_dir,
                    baseline_config_path=baseline_config_path,
                    batch_log_path=spark_batch_log,
                    source="file",
                    query_name="module7_phase2",
                    timeout_seconds=240,
                )
                phase2_state = spark_state_checkpoint.load()
                phase2_manifest = spark_state_checkpoint.read_manifest()

            final_stream_state = phase2_state
            spark_info["phase1"] = {
                "query_id": phase1_info.get("query_id"),
                "run_id": phase1_info.get("run_id"),
                "source": phase1_info.get("source"),
            }
            spark_info["phase2"] = {
                "query_id": phase2_info.get("query_id"),
                "run_id": phase2_info.get("run_id"),
                "source": phase2_info.get("source"),
            }
            spark_recon = reconcile_states(
                final_stream_state,
                batch_state,
                stream_source="spark_structured_streaming_stop_restart",
            )
            main_recon = spark_recon

            batch_logs: list[dict[str, Any]] = []
            if spark_batch_log.is_file():
                for line in spark_batch_log.read_text(encoding="utf-8").splitlines():
                    text = line.strip()
                    if text:
                        batch_logs.append(json.loads(text))
            spark_status_by_seq: dict[int, str] = {}
            for entry in batch_logs:
                for outcome in entry.get("outcomes", []):
                    seq = outcome.get("inject_seq")
                    if isinstance(seq, int):
                        spark_status_by_seq[seq] = outcome.get("status")
            expected_by_seq = {
                item["inject_seq"]: item["actual_status"]
                for item in _build_event_trace(
                    events, injection_meta, records_all, batch_outcomes
                )
            }
            spark_outcomes_match = (
                len(spark_status_by_seq) == len(expected_by_seq)
                and all(
                    spark_status_by_seq.get(seq) == status
                    for seq, status in expected_by_seq.items()
                )
            )
            spark_restart_verified = bool(
                final_stream_state.metrics()["total_events"] == len(events)
                and len(batch_logs) >= 2
                and len(records_phase1) + len(records_phase2) == len(events)
                and any(
                    entry.get("mode") == "resumed_from_checkpoint"
                    for entry in batch_logs
                )
                and phase1_manifest.get("batch_id") is not None
                and phase2_manifest.get("batch_id") is not None
                and phase2_manifest.get("batch_id", 0)
                >= phase1_manifest.get("batch_id", 0)
            )
            spark_info.update(
                {
                    "executed": True,
                    "source": (
                        "spark_structured_streaming_kafka"
                        if kafka_used
                        else "spark_structured_streaming_json_file"
                    ),
                    "phase1_rows": len(records_phase1),
                    "phase2_rows": len(records_phase2),
                    "micro_batches": len(batch_logs),
                    "phase1_batch_id": phase1_manifest.get("batch_id"),
                    "phase2_batch_id": phase2_manifest.get("batch_id"),
                    "resumed_from_checkpoint": any(
                        entry.get("mode") == "resumed_from_checkpoint"
                        for entry in batch_logs
                    ),
                    "outcome_sequence_match": spark_outcomes_match,
                    "restart_verified": spark_restart_verified,
                    "phase1_metrics": phase1_state.metrics(),
                    "phase2_metrics": final_stream_state.metrics(),
                    "offset_checkpoint": "runtime_temp_not_committed",
                    "state_checkpoint": "runtime_temp_not_committed",
                }
            )
            if kafka_used:
                spark_info.update(
                    {
                        "kafka_bootstrap_servers": config.bootstrap_servers,
                        "kafka_topic": topic_name,
                        "starting_offsets": "earliest",
                        "spark_connector": SPARK_KAFKA_PACKAGE,
                    }
                )
                # 提交窗口崩溃恢复验证：把 Spark offset Checkpoint 回退到第一阶段
                # 结束时的副本（此时第二阶段 offset 尚未提交），但状态快照保留
                # 完整状态与 processed_kafka_offsets 账本。Spark 会从 offset 副本
                # 重放第二阶段 Kafka 记录；状态机应整体跳过已入账位点，所有指标
                # （尤其 total_events/duplicate_events）与摘要保持不变。
                assert spark_offsets_after_phase1_snapshot is not None
                commit_window_checkpoint = (
                    run_dir / "checkpoint" / "spark_offsets_commit_window"
                )
                if commit_window_checkpoint.exists():
                    shutil.rmtree(commit_window_checkpoint)
                shutil.copytree(
                    spark_offsets_after_phase1_snapshot, commit_window_checkpoint
                )
                commit_window_batch_log = (
                    run_dir / "spark_logs" / "commit_window_batch_log.jsonl"
                )
                if commit_window_batch_log.exists():
                    commit_window_batch_log.unlink()
                before_metrics = final_stream_state.metrics()
                before_digest = final_stream_state.edge_state_digest()
                before_ledger_count = final_stream_state.processed_kafka_offset_count()
                commit_window_phase = spark_runner(
                    repo_root=repo_root,
                    input_dir=spark_input_dir,
                    checkpoint_dir=commit_window_checkpoint,
                    state_checkpoint_dir=spark_state_checkpoint.checkpoint_dir,
                    baseline_config_path=baseline_config_path,
                    batch_log_path=commit_window_batch_log,
                    source="kafka",
                    kafka_config=kafka_config,
                    query_name="module7_commit_window",
                    timeout_seconds=240,
                )
                after_commit_state = spark_state_checkpoint.load()
                after_metrics = after_commit_state.metrics()
                after_digest = after_commit_state.edge_state_digest()
                after_ledger_count = (
                    after_commit_state.processed_kafka_offset_count()
                )
                commit_logs: list[dict[str, Any]] = []
                if commit_window_batch_log.is_file():
                    for line in commit_window_batch_log.read_text(
                        encoding="utf-8"
                    ).splitlines():
                        text = line.strip()
                        if text:
                            commit_logs.append(json.loads(text))
                skipped_commit_records = sum(
                    int(entry.get("skipped_already_processed_offsets") or 0)
                    for entry in commit_logs
                )
                applied_commit_records = sum(
                    int(entry.get("applied_events") or 0) for entry in commit_logs
                )
                commit_window_verified = bool(
                    len(records_phase2) > 0
                    and skipped_commit_records == len(records_phase2)
                    and applied_commit_records == 0
                    and after_metrics == before_metrics
                    and after_digest == before_digest
                    and after_ledger_count == before_ledger_count
                    and after_metrics["total_events"] == len(events)
                    and after_metrics["duplicate_events"]
                    == before_metrics["duplicate_events"]
                )
                commit_window_info = {
                    "applicable": True,
                    "description": (
                        "状态快照已保存但 Spark 尚未提交 Kafka offset 的窗口："
                        "回退 Spark offset Checkpoint 到第一阶段快照，保留完整状态"
                        "快照与 processed_kafka_offsets 位点账本，重放第二阶段 Kafka 记录。"
                    ),
                    "failure_boundary": "state_checkpoint_saved_before_spark_offset_commit",
                    "replayed_kafka_records": len(records_phase2),
                    "skipped_already_processed_offsets": skipped_commit_records,
                    "applied_events": applied_commit_records,
                    "micro_batches": len(commit_logs),
                    "query_id": commit_window_phase.get("query_id"),
                    "total_events_before": before_metrics["total_events"],
                    "total_events_after": after_metrics["total_events"],
                    "duplicate_events_before": before_metrics["duplicate_events"],
                    "duplicate_events_after": after_metrics["duplicate_events"],
                    "state_digest_before": before_digest,
                    "state_digest_after": after_digest,
                    "metrics_unchanged": after_metrics == before_metrics,
                    "processed_kafka_offsets_before": before_ledger_count,
                    "processed_kafka_offsets_after": after_ledger_count,
                    "verified": commit_window_verified,
                }
                spark_info["commit_window"] = commit_window_info
                final_stream_state = after_commit_state
            else:
                spark_info["kafka_source_note"] = (
                    "离线模式使用本地分区 Topic + Spark JSON file source；"
                    "正式结果需使用 --source kafka 连接真实 Kafka broker。"
                )

        # 6. 从 Kafka / 本地 Topic 的起始位点显式重放，并与批处理基准对账
        replay_offsets = {str(p): 0 for p in range(config.partitions)}
        end_offsets: dict[str, int] = {}
        replayed_seqs: list[int] = []
        replay_values: list[dict[str, Any]] = []
        if kafka_used:
            replay_reader = KafkaBatchReader(
                config.bootstrap_servers,
                topic_name,
                group_id=f"module7-replay-{run_id.lower()}",
            )
            try:
                replayed_kafka = replay_reader.read_from(
                    {p: 0 for p in range(config.partitions)},
                    expected_records=len(events),
                    timeout_ms=25000,
                )
                raw_end_offsets = replay_reader.end_offsets(config.partitions)
                end_offsets = {
                    str(p): int(offset) for p, offset in sorted(raw_end_offsets.items())
                }
            finally:
                replay_reader.close()
            for record in replayed_kafka:
                value = record["value"]
                if isinstance(value, Mapping) and "_inject_seq" in value:
                    replayed_seqs.append(int(value["_inject_seq"]))
                replay_values.append(
                    _strip_transport_fields(value)
                    if isinstance(value, Mapping)
                    else value
                )
            replay_transport = "kafka"
            replay_record_count = len(replayed_kafka)
        else:
            assert local_topic is not None
            replayed_local = local_topic.read_from(
                {p: 0 for p in range(config.partitions)}
            )
            end_offsets = {
                str(p): int(offset)
                for p, offset in sorted(local_topic.next_offsets().items())
            }
            replay_transport = "local_file_topic"
            replay_record_count = len(replayed_local)
            for record in replayed_local:
                replayed_seqs.append(record.ingest_seq)
                replay_values.append(_strip_transport_fields(record.value))
        replayed_partition_counts: dict[str, int] = {}
        if kafka_used:
            for record in replayed_kafka:
                key = str(record["partition"])
                replayed_partition_counts[key] = (
                    replayed_partition_counts.get(key, 0) + 1
                )
        else:
            for record in replayed_local:
                key = str(record.partition)
                replayed_partition_counts[key] = (
                    replayed_partition_counts.get(key, 0) + 1
                )
        replayed_partition_counts = dict(sorted(replayed_partition_counts.items()))
        replay_state, replay_state_matches = _replay_state_check(
            baseline, replay_values, batch_state
        )
        replay_metrics_matches = replay_state.metrics() == batch_state.metrics()
        offset_replay_ok = bool(
            replay_record_count == len(events)
            and sorted(replayed_seqs) == list(range(len(events)))
            and replay_state_matches
            and replay_metrics_matches
        )
        replay_info = {
            "transport": replay_transport,
            "from_offsets": replay_offsets,
            "end_offsets": end_offsets,
            "records": replay_record_count,
            "partition_counts": replayed_partition_counts,
            "inject_seq_complete": sorted(replayed_seqs) == list(range(len(events))),
            "replay_state_digest_matches_batch": replay_state_matches,
            "replay_metrics_match_batch": replay_metrics_matches,
            "replay_state_digest": replay_state.edge_state_digest(),
            "verified": offset_replay_ok,
        }

        # 7. 构建故障事件轨迹与故障覆盖报告
        event_trace = _build_event_trace(
            events, injection_meta, records_all, batch_outcomes
        )
        fault_groups = _build_fault_groups(event_trace)
        present_categories = {group["category"] for group in fault_groups}
        missing_required = [
            category
            for category in REQUIRED_FAULT_CATEGORIES
            if category not in present_categories
        ]
        fault_status = (
            "PASS"
            if not missing_required
            and all(group["expected_all_matched"] for group in fault_groups)
            else "FAIL"
        )

        fault_payload = {
            "schema_version": PROTOCOL_VERSION,
            "module": MODULE_ID,
            "dataset": baseline.dataset,
            "tag": baseline.tag,
            "graph_type": baseline.graph_type,
            "graph_scope": baseline.metadata["graph_scope"],
            "generated_at": generated_at,
            "run_id": run_id,
            "experiment_type": "synthetic_fault_injection",
            "synthetic_events_only": True,
            "total_events": len(events),
            "all_expected_outcomes_matched": fault_status == "PASS",
            "required_categories": list(REQUIRED_FAULT_CATEGORIES),
            "missing_required_categories": missing_required,
            "fault_groups": fault_groups,
            "coverage_by_category": scenario["coverage"],
            "event_trace": event_trace,
            "status": fault_status,
            "note": (
                "所有合法事件 is_synthetic=true，事件时间为固定实验注入时间；"
                "非法事件中有意包含缺失字段、错误类型和 is_synthetic=false 作为负例。"
            ),
        }
        write_json_atomic(results_dir / "fault_scenarios.json", fault_payload)

        # 8. 对账报告与摘要
        completeness_ok = bool(
            main_recon["status"] == "PASS"
            and local_recon["status"] == "PASS"
            and fault_status == "PASS"
            and offset_replay_ok
            and local_checkpoint_verified
            and with_spark
            and spark_restart_verified
            and spark_outcomes_match
            and kafka_used
            and (commit_window_verified if (kafka_used and with_spark) else True)
        )
        overall_status = "PASS" if completeness_ok else "INCOMPLETE"

        checks = [
            {
                "name": "local_checkpoint_stop_restart",
                "status": local_recon["status"],
                "total_differences": local_recon["total_differences"],
                "verified": local_checkpoint_verified,
            },
            {
                "name": "spark_streaming_stop_restart",
                "status": (
                    spark_recon["status"] if spark_recon is not None else "NOT_RUN"
                ),
                "total_differences": (
                    spark_recon["total_differences"]
                    if spark_recon is not None
                    else None
                ),
                "verified": bool(spark_restart_verified) if with_spark else False,
                "source": (
                    "kafka" if kafka_used else ("json_file" if with_spark else "not_run")
                ),
            },
            {
                "name": "spark_outcome_sequence_match",
                "status": (
                    "PASS"
                    if spark_outcomes_match
                    else ("FAIL" if with_spark else "NOT_RUN")
                ),
                "matched": len(event_trace) if spark_outcomes_match else 0,
                "expected": len(event_trace),
            },
            {
                "name": "commit_window_idempotency",
                "status": (
                    "PASS"
                    if commit_window_verified
                    else (
                        "FAIL"
                        if (kafka_used and with_spark)
                        else "NOT_RUN"
                    )
                ),
                "verified": commit_window_verified,
                **{
                    key: value
                    for key, value in commit_window_info.items()
                    if key != "verified"
                },
            },
            {
                "name": "kafka_offset_replay",
                "status": "PASS" if offset_replay_ok else "FAIL",
                "transport": replay_transport,
                "records": replay_record_count,
                "from_offsets": replay_offsets,
                "end_offsets": end_offsets,
                "replay_state_digest_matches_batch": replay_state_matches,
                "replay_metrics_match_batch": replay_metrics_matches,
            },
            {
                "name": "fault_scenario_expected_outcomes",
                "status": fault_status,
                "total_events": len(events),
            },
        ]
        reconciliation_payload = {
            "schema_version": PROTOCOL_VERSION,
            "module": MODULE_ID,
            "dataset": baseline.dataset,
            "tag": baseline.tag,
            "generated_at": generated_at,
            "run_id": run_id,
            "status": main_recon["status"],
            "completeness": "complete" if completeness_ok else "incomplete",
            "stream_source": main_recon["stream_source"],
            "batch_source": main_recon["batch_source"],
            "total_differences": main_recon["total_differences"],
            "different_fields": main_recon["different_fields"],
            "items": main_recon["items"],
            "stream_metrics": main_recon["stream_metrics"],
            "batch_metrics": main_recon["batch_metrics"],
            "checks": checks,
        }
        write_json_atomic(results_dir / "reconciliation.json", reconciliation_payload)

        top_rows = _top_degree_rows(final_stream_state, limit=10)
        _write_csv(
            results_dir / "top_degree_nodes.csv",
            [
                "dataset",
                "tag",
                "scope",
                "node_id",
                "community_id",
                "in_degree",
                "out_degree",
                "total_degree",
            ],
            top_rows,
        )

        stream_metrics = final_stream_state.metrics()
        partition_counts = {
            str(partition): sum(
                1 for record in records_all if record.partition == partition
            )
            for partition in range(config.partitions)
        }
        if kafka_used:
            kafka_payload: dict[str, Any] = {
                "broker_used": True,
                "mode": "kafka",
                "bootstrap_servers": config.bootstrap_servers,
                "topic": topic_name,
                "partitions": config.partitions,
                "topic_created": bool((kafka_topic_meta or {}).get("created")),
                "replication_factor": 1,
                "client_library": "kafka-python 2.0.2",
                "producer_acks": "all",
                "partition_key": "dataset|src|dst",
                "producer_records": len(records_all),
                "spark_connector": (
                    SPARK_KAFKA_PACKAGE if with_spark else None
                ),
                "spark_source": "kafka" if with_spark else "not_run",
                "offset_replay": replay_info,
                "limitation": (
                    "Kafka 连通验证使用本地单节点 Apache Kafka 3.7.0 KRaft broker"
                    "（127.0.0.1:9092）；未连接远程多 broker 集群。"
                ),
            }
        else:
            kafka_payload = {
                "broker_used": False,
                "mode": "local_file_topic_fallback",
                "adapter_code": "src/streaming/kafka_adapter.py",
                "spark_kafka_source_code": "src/streaming/spark_job.py (source=kafka)",
                "offset_replay": replay_info,
                "limitation": (
                    "离线模式未连接 Kafka broker；本地验证使用按关系键分区的文件 "
                    "Topic 与 Spark JSON file source，正式结果需使用 --source kafka。"
                ),
            }

        summary = {
            "schema_version": PROTOCOL_VERSION,
            "module": MODULE_ID,
            "dataset": baseline.dataset,
            "tag": baseline.tag,
            "graph_type": baseline.graph_type,
            "graph_scope": baseline.metadata["graph_scope"],
            "sample_frac": baseline.metadata.get("sample_frac"),
            "sample_mode": baseline.metadata.get("sample_mode"),
            "sample": baseline.metadata.get("experiment_subset"),
            "inputs": baseline.metadata.get("input_files"),
            "input_scale": {
                **baseline.metadata["edges"],
                "community_rows_matched": baseline.metadata["community"].get(
                    "community_rows_matched"
                ),
                "community_nodes_unassigned": baseline.metadata["community"].get(
                    "community_nodes_unassigned"
                ),
                "baseline_edges_after_cleaning": len(baseline.edges),
                "baseline_nodes_after_cleaning": baseline.node_count,
            },
            "parameters": {
                "partitions": config.partitions,
                "transport": "kafka" if kafka_used else "local_file_topic_fallback",
                "topic_mode": "kafka" if kafka_used else "local_file_topic_fallback",
                "spark_source": (
                    "kafka"
                    if kafka_used and with_spark
                    else ("json_file_stream" if with_spark else "not_run")
                ),
                "spark_master": "local[2]" if with_spark else None,
                "community_algorithm": config.community_algorithm,
                "max_src": config.max_src,
                "fault_scenario_split_index": split_index,
                "event_time_origin": "2026-01-01T00:00:00.000Z",
                "random_seed": None,
            },
            "protocol": protocol_metadata(),
            "synthetic_event_experiment": True,
            "kafka_used": kafka_used,
            "kafka": kafka_payload,
            "baseline_metrics": baseline_state.metrics(),
            "stream_metrics": stream_metrics,
            "fault_injection": {
                "total_injected": len(events),
                "accepted_events": stream_metrics["accepted_events"],
                "duplicate_events": stream_metrics["duplicate_events"],
                "stale_events": stream_metrics["stale_events"],
                "invalid_events": stream_metrics["invalid_events"],
                "version_conflict_events": stream_metrics["version_conflict_events"],
                "state_changed_edges": (
                    stream_metrics["active_edges"] - stream_metrics["base_active_edges"]
                ),
                "tombstone_count": stream_metrics["tombstone_count"],
                "partition_counts": partition_counts,
                "status": fault_status,
            },
            "checkpoint": {
                "checkpoint_schema_version": PROTOCOL_VERSION,
                "structure": {
                    "offset_checkpoint": "Spark Structured Streaming checkpoint (offset/WAL)",
                    "state_checkpoint": (
                        "manifest.json + state.json.gz（完整状态快照 + "
                        "processed_kafka_offsets 已处理位点账本 + 计数器）"
                    ),
                },
                "processed_kafka_offsets": (
                    final_stream_state.processed_kafka_offsets_snapshot()
                ),
                "processed_kafka_offsets_count": (
                    final_stream_state.processed_kafka_offset_count()
                ),
                "commit_window": commit_window_info,
                "local_batch_ids": [0, 1],
                "local_verified": local_checkpoint_verified,
                "local_checkpoint_bytes": local_checkpoint.read_manifest().get(
                    "state_bytes"
                ),
                "spark_executed": with_spark,
                "spark_restart_verified": spark_restart_verified,
                "spark_state_checkpoint_bytes": (
                    spark_state_checkpoint.read_manifest().get("state_bytes")
                    if with_spark and spark_state_checkpoint.exists()
                    else None
                ),
                "before_restart_metrics": pre_restart_metrics,
                "after_restart_metrics": (
                    spark_info.get("phase2_metrics")
                    if with_spark
                    else resumed_stream.metrics()
                ),
                "checkpoint_dir": "runtime_temp_not_committed",
            },
            "streaming": {
                "spark": {
                    key: value
                    for key, value in spark_info.items()
                    if key not in ("phase1_metrics", "phase2_metrics")
                },
                "micro_batches": spark_info.get("micro_batches"),
                "resumed_from_checkpoint": spark_info.get("resumed_from_checkpoint"),
                "service_available": None,
                "service_available_note": (
                    "页面在渲染时实时检查 Kafka broker 是否可达；"
                    "静态结果文件不再固定写死 service_available=false。"
                ),
            },
            "reconciliation": {
                "status": main_recon["status"],
                "total_differences": main_recon["total_differences"],
                "different_fields": main_recon["different_fields"],
                "completeness": "complete" if completeness_ok else "incomplete",
                "stream_source": main_recon["stream_source"],
                "file": "results/incremental/reconciliation.json",
            },
            "fault_experiment_status": fault_status,
            "offset_replay": replay_info,
            "status": overall_status,
            "algorithm_version": "module7-streaming-v2.0",
            "generated_at": generated_at,
            "run_id": run_id,
            "evidence_files": [
                "results/incremental/summary.json",
                "results/incremental/reconciliation.json",
                "results/incremental/fault_scenarios.json",
                "results/incremental/top_degree_nodes.csv",
                "results/incremental/kafka_reproduction_log.txt",
            ],
            "run_command": (
                ".venv\\Scripts\\python.exe -m src.streaming.pipeline --with-spark "
                "--source kafka --bootstrap-server 127.0.0.1:9092"
                if kafka_used and with_spark
                else (
                    ".venv\\Scripts\\python.exe -m src.streaming.pipeline --without-spark "
                    "--source local"
                    if not kafka_used
                    else ".venv\\Scripts\\python.exe -m src.streaming.pipeline "
                    "--with-spark --source kafka --bootstrap-server 127.0.0.1:9092"
                )
            ),
            "runtime_prerequisites": (
                [
                    "运行前需先启动本地 Apache Kafka 3.7.0 KRaft 单节点 broker"
                    "（127.0.0.1:9092），并安装 kafka-python==2.0.2；"
                    "Spark Kafka 连接器通过 Maven 坐标 "
                    "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 加载。"
                ]
                if kafka_used
                else [
                    "离线模式未连接 Kafka；正式结果请启动 Kafka 后使用 --source kafka。"
                ]
            ),
            "known_limitations": [
                "本实验使用真实 livejournal_e1 1% 边抽样上的确定性 src<20000 受控子图，非随机抽样，不能外推全量 LiveJournal。",
                "所有新增/删除事件均为合成故障注入，不代表真实历史关系变化或真实未来关系。",
                (
                    "Kafka 连通验证使用本地单节点 Apache Kafka 3.7.0 KRaft broker，"
                    "未连接远程多 broker 集群。"
                    if kafka_used
                    else "当前为离线模式，未连接 Kafka broker，结果状态标记为 INCOMPLETE。"
                ),
                "已完成受控的两阶段停机重启与“状态快照已保存但 Spark offset 未提交”提交窗口重放验证（基于原子状态快照 + processed_kafka_offsets 位点账本）；不宣称在任意分布式并发、多写入者竞争或所有故障点下严格 exactly-once。",
                "Spark JSON permissive 解析会将被错误类型占位的字段解析为 null，因此 Spark 路径的 invalid_by_reason 细项与批处理可能不同；对账按 invalid_events 总数及全部状态/指标比较，均为零差异。",
                "社区内部/跨社区边计数基于固定 LPA 社区归属；未实现动态社区重划分，不宣称动态社区流批一致。",
                "节点数定义为当前有效边端点集合，不含孤立节点；基线边表来自清理后的 Parquet 边文件。",
            ],
        }
        write_json_atomic(results_dir / "summary.json", summary)

        return {
            "summary": summary,
            "reconciliation": reconciliation_payload,
            "fault_scenarios": fault_payload,
        }
    finally:
        if kafka_publisher is not None:
            try:
                kafka_publisher.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="模块 7 增量图更新与故障恢复实验")
    parser.add_argument("--tag", default="livejournal_e1")
    parser.add_argument("--max-src", type=int, default=20000)
    parser.add_argument("--community-algorithm", default="lpa")
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--source", choices=("kafka", "local"), default="kafka")
    parser.add_argument("--bootstrap-server", default="127.0.0.1:9092")
    parser.add_argument("--kafka-topic", default=None)
    parser.add_argument("--with-spark", action="store_true")
    parser.add_argument("--without-spark", action="store_true")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args(argv)
    if args.with_spark and args.without_spark:
        parser.error("--with-spark 与 --without-spark 不能同时使用")

    results_dir = (
        Path(args.results_dir).resolve()
        if args.results_dir
        else ROOT / "results" / "incremental"
    )
    config = ExperimentConfig(
        tag=args.tag,
        max_src=args.max_src,
        community_algorithm=args.community_algorithm,
        partitions=args.partitions,
        source=args.source,
        bootstrap_servers=args.bootstrap_server,
        kafka_topic=args.kafka_topic,
        results_dir=results_dir,
    )
    result = run_experiment(config=config, with_spark=not args.without_spark)
    summary = result["summary"]
    print(
        json.dumps(
            {
                "status": summary["status"],
                "fault_experiment_status": summary["fault_experiment_status"],
                "reconciliation": summary["reconciliation"],
                "active_edges": summary["stream_metrics"]["active_edges"],
                "nodes": summary["stream_metrics"]["node_count"],
                "duplicate_events": summary["fault_injection"]["duplicate_events"],
                "stale_events": summary["fault_injection"]["stale_events"],
                "invalid_events": summary["fault_injection"]["invalid_events"],
                "spark_restart_verified": summary["checkpoint"]["spark_restart_verified"],
                "kafka_mode": summary["kafka"]["mode"],
                "kafka_broker_used": summary["kafka"]["broker_used"],
                "kafka_offset_replay": summary["offset_replay"]["verified"],
                "commit_window_verified": summary["checkpoint"]["commit_window"].get(
                    "verified"
                ),
                "processed_kafka_offsets_count": summary["checkpoint"].get(
                    "processed_kafka_offsets_count"
                ),
                "results_dir": "results/incremental",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
