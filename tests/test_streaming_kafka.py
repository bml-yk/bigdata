# -*- coding: utf-8 -*-
"""模块 7 真实 Kafka 适配与正式结果门禁测试。"""
from __future__ import annotations

import json
import shutil
import socket
import uuid
from pathlib import Path

import pytest

from src.streaming import injection_service
from src.streaming.checkpoint import CheckpointManager
from src.streaming.kafka_adapter import (
    KafkaBatchReader,
    KafkaEventPublisher,
    ensure_topic,
)
from src.streaming.pipeline import _strip_transport_fields
from src.streaming.protocol import make_event
from src.streaming.spark_job import _process_batch
from src.streaming.state import IncrementalGraphState
from src.streaming.validation import validate_result_bundle

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "incremental"
BOOTSTRAP = "127.0.0.1:9092"


def _broker_available() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 9092), timeout=0.5):
            return True
    except OSError:
        return False


def test_transport_inject_seq_is_not_part_of_protocol_event():
    raw = make_event(
        event_id="evt-transport-1",
        dataset="livejournal_e1",
        operation="add",
        src=1,
        dst=2,
        version=1,
        event_time="2026-01-01T00:00:00Z",
    )
    with_seq = {**raw, "_inject_seq": 3}
    assert _strip_transport_fields(with_seq) == raw
    assert "_inject_seq" not in _strip_transport_fields(with_seq)


def test_result_validator_rejects_local_fallback_as_formal_pass(tmp_path):
    for filename in ("summary.json", "reconciliation.json", "fault_scenarios.json"):
        shutil.copy2(RESULTS_DIR / filename, tmp_path / filename)
    summary_path = tmp_path / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["kafka"]["broker_used"] = False
    summary["kafka"]["mode"] = "local_file_topic_fallback"
    summary["parameters"]["spark_source"] = "json_file_stream"
    summary["streaming"]["spark"]["source"] = "spark_structured_json_file"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    reconciliation_path = tmp_path / "reconciliation.json"
    reconciliation = json.loads(reconciliation_path.read_text(encoding="utf-8"))
    for check in reconciliation.get("checks", []):
        if check.get("name") == "kafka_offset_replay":
            check["transport"] = "local_file_topic"
        if check.get("name") == "spark_streaming_stop_restart":
            check["source"] = "json_file"
    reconciliation_path.write_text(
        json.dumps(reconciliation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    result = validate_result_bundle(tmp_path)
    assert result["valid"] is False
    joined = " ".join(result["errors"])
    assert "kafka.broker_used" in joined
    assert "spark_source" in joined
    assert "kafka_offset_replay" in joined


@pytest.mark.skipif(not _broker_available(), reason="本地 Kafka broker 未启动")
def test_real_kafka_roundtrip_if_broker_running():
    topic = f"module7-pytest-{uuid.uuid4().hex[:10]}"
    info = ensure_topic(BOOTSTRAP, topic, partitions=2)
    assert info["partitions"] == 2
    events = [
        make_event(
            event_id="kafka-test-1",
            dataset="livejournal_e1",
            operation="add",
            src=10,
            dst=20,
            version=1,
            event_time="2026-01-01T00:00:00Z",
        ),
        make_event(
            event_id="kafka-test-2",
            dataset="livejournal_e1",
            operation="delete",
            src=10,
            dst=20,
            version=2,
            event_time="2026-01-01T00:00:01Z",
        ),
    ]
    publisher = KafkaEventPublisher(BOOTSTRAP, topic, client_id="pytest-publisher")
    try:
        produced = [publisher.publish(events[0], 0), publisher.publish(events[1], 1)]
    finally:
        publisher.close()
    assert produced[0]["key"] == produced[1]["key"] == "livejournal_e1|10|20"
    # 同一关系键必须落入同一 Kafka 分区并保持 offset 递增。
    assert produced[0]["partition"] == produced[1]["partition"]
    assert produced[1]["offset"] == produced[0]["offset"] + 1

    reader = KafkaBatchReader(
        BOOTSTRAP, topic, group_id=f"pytest-replay-{uuid.uuid4().hex[:8]}"
    )
    try:
        replay = reader.read_from(
            {0: 0, 1: 0}, expected_records=2, timeout_ms=10000
        )
        ends = reader.end_offsets(2)
    finally:
        reader.close()
    assert len(replay) == 2
    assert sorted(item["value"]["_inject_seq"] for item in replay) == [0, 1]
    assert sum(ends.values()) == 2


class _FakeRow:
    def __init__(self, data: dict):
        self._data = data

    def asDict(self, recursive: bool = True) -> dict:
        return dict(self._data)


class _FakeBatchDF:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def collect(self):
        return [_FakeRow(row) for row in self._rows]


def test_commit_window_replay_skips_processed_kafka_offsets(tmp_path):
    """最小事件序列复现：状态快照已保存但 Spark offset 未提交时重放。

    第二次用同一批 Kafka 记录（相同 partition/offset）调用 foreachBatch，
    必须整批跳过，不能再次进入状态机改变 total_events/duplicate_events。
    """
    manager = CheckpointManager(tmp_path / "state")
    manager.save(
        IncrementalGraphState("livejournal_e1"),
        batch_id=0,
        metadata={"phase": "baseline"},
    )
    batch_log = tmp_path / "batch_log.jsonl"
    rows = [
        {
            "event_id": "commit-window-1",
            "dataset": "livejournal_e1",
            "operation": "add",
            "src": 1,
            "dst": 2,
            "version": 1,
            "event_time": "2026-01-01T00:00:00Z",
            "is_synthetic": True,
            "_inject_seq": 0,
            "_kafka_partition": 0,
            "_kafka_offset": 0,
        },
        {
            "event_id": "commit-window-2",
            "dataset": "livejournal_e1",
            "operation": "add",
            "src": 2,
            "dst": 3,
            "version": 1,
            "event_time": "2026-01-01T00:00:01Z",
            "is_synthetic": True,
            "_inject_seq": 1,
            "_kafka_partition": 0,
            "_kafka_offset": 1,
        },
    ]
    _process_batch(
        _FakeBatchDF(rows),
        0,
        repo_root=str(ROOT),
        state_checkpoint_dir=str(manager.checkpoint_dir),
        baseline_config_path="unused",
        batch_log_path=str(batch_log),
    )
    first_state = manager.load()
    first_metrics = first_state.metrics()
    assert first_metrics["total_events"] == 2
    assert first_metrics["duplicate_events"] == 0
    assert first_state.processed_kafka_offset_count() == 2

    # 模拟崩溃窗口：Spark offset 未提交，重启后重放同一批 Kafka 记录。
    _process_batch(
        _FakeBatchDF(rows),
        0,
        repo_root=str(ROOT),
        state_checkpoint_dir=str(manager.checkpoint_dir),
        baseline_config_path="unused",
        batch_log_path=str(batch_log),
    )
    second_state = manager.load()
    assert second_state.metrics() == first_metrics
    assert second_state.metrics()["total_events"] == 2
    assert second_state.metrics()["duplicate_events"] == 0
    assert second_state.edge_state_digest() == first_state.edge_state_digest()
    assert second_state.processed_kafka_offset_count() == 2
    log_entries = [
        json.loads(line)
        for line in batch_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert log_entries[1]["mode"] == "resumed_from_checkpoint"
    assert log_entries[1]["skipped_already_processed_offsets"] == 2
    assert log_entries[1]["applied_events"] == 0
    assert log_entries[1]["outcomes"] == []


class _FakePublisher:
    def __init__(self):
        self.topic = "demo-topic"
        self._offset = 0
        self.closed = False

    def publish(self, event, inject_seq=None):
        meta = {
            "topic": self.topic,
            "partition": 0,
            "offset": self._offset,
            "key": f"{event.get('dataset')}|{event.get('src')}|{event.get('dst')}",
        }
        self._offset += 1
        return meta

    def close(self):
        self.closed = True


def test_injection_service_builds_synthetic_demo_events_and_status(tmp_path):
    publisher = _FakePublisher()
    result = injection_service.inject_fault_event(
        "同一 add 重复发送",
        summary={"kafka": {"bootstrap_servers": "127.0.0.1:1"}},
        runtime_root=tmp_path,
        topic="demo-topic",
        publisher=publisher,
    )
    assert result["ok"] is True
    assert result["published_count"] == 2
    assert all(record["is_synthetic"] is True for record in result["records"])
    assert result["records"][0]["event_id"] == result["records"][1]["event_id"]
    assert result["records"][1]["offset"] == result["records"][0]["offset"] + 1
    last = injection_service.read_last_injection(tmp_path)
    assert last["fault_type"] == "same_add_repeated"
    assert last["topic"] == "demo-topic"

    status = injection_service.get_status(
        {"kafka": {"bootstrap_servers": "127.0.0.1:1"}}, timeout=0.1
    )
    assert status["available"] is False
    assert status["reason"] in {"broker_unreachable", "client_missing"}


@pytest.mark.skipif(not _broker_available(), reason="本地 Kafka broker 未启动")
def test_real_kafka_dashboard_injection_if_broker_running(tmp_path):
    topic = f"module7-inject-test-{uuid.uuid4().hex[:8]}"
    summary = {"kafka": {"bootstrap_servers": BOOTSTRAP}}
    status = injection_service.get_status(summary)
    assert status["available"] is True
    result = injection_service.inject_fault_event(
        "delete_tombstone",
        summary=summary,
        runtime_root=tmp_path,
        topic=topic,
    )
    assert result["ok"] is True
    assert result["published_count"] == 1
    record = result["records"][0]
    assert record["operation"] == "delete"
    assert record["is_synthetic"] is True
    assert record["topic"] == topic
    assert record["offset"] == 0
    last = injection_service.read_last_injection(tmp_path)
    assert last["records"][0]["event_id"] == record["event_id"]
