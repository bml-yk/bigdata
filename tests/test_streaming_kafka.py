# -*- coding: utf-8 -*-
"""模块 7 真实 Kafka 适配与正式结果门禁测试。"""
from __future__ import annotations

import json
import shutil
import socket
import uuid
from pathlib import Path

import pytest

from src.streaming.kafka_adapter import (
    KafkaBatchReader,
    KafkaEventPublisher,
    ensure_topic,
)
from src.streaming.pipeline import _strip_transport_fields
from src.streaming.protocol import make_event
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
