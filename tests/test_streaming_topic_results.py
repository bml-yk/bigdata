# -*- coding: utf-8 -*-
"""本地分区 Topic、Kafka 适配键、结果包与页面数据接口测试。"""
from __future__ import annotations

import json
from pathlib import Path

from src.streaming.kafka_adapter import partition_key_bytes, validate_kafka_event
from src.streaming.page_interface import load_page_payload, load_top_degree_rows
from src.streaming.protocol import make_event, partition_for_event, relation_key
from src.streaming.topic import LocalFileTopic
from src.streaming.validation import validate_result_bundle

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "incremental"


def _event(event_id, dataset="livejournal_e1", src=10, dst=20, version=1):
    return make_event(
        event_id=event_id,
        dataset=dataset,
        operation="add",
        src=src,
        dst=dst,
        version=version,
        event_time="2026-01-01T00:00:00Z",
    )


def test_local_topic_partitions_offsets_and_offset_replay(tmp_path):
    topic = LocalFileTopic(tmp_path / "topic", topic="events", partitions=4)
    events = [_event(f"evt-{i}", src=i, dst=i + 100) for i in range(12)]
    records = topic.produce_many(events, metas=[{"fault_type": "normal"} for _ in events])
    assert [record.ingest_seq for record in records] == list(range(12))
    assert topic.total_records() == 12
    assert sum(topic.partition_counts().values()) == 12
    # 同一关系稳定落到同一分区
    for event, record in zip(events, records):
        assert record.partition == partition_for_event(event, 4)
        assert record.key == relation_key(event)

    by_partition = {}
    for record in records:
        by_partition.setdefault(record.partition, []).append(record.offset)
    for offsets in by_partition.values():
        assert offsets == list(range(len(offsets)))

    assert [record.ingest_seq for record in topic.read_all()] == list(range(12))
    start_offsets = {partition: 1 for partition in range(4)}
    replayed = topic.read_from(start_offsets)
    expected = [
        record.ingest_seq
        for record in records
        if record.offset >= start_offsets[record.partition]
    ]
    assert [record.ingest_seq for record in replayed] == expected

    # 重新打开 Topic 后 offset 继续递增，不从 0 覆盖
    reopened = LocalFileTopic(tmp_path / "topic", topic="events", partitions=4)
    extra = reopened.produce(_event("evt-extra", src=50, dst=60))
    assert extra.offset == topic.partition_counts()[extra.partition]
    assert reopened.total_records() == 13


def test_local_topic_accepts_invalid_event_raw_payload(tmp_path):
    topic = LocalFileTopic(tmp_path / "topic", topic="events", partitions=2)
    invalid = {"event_id": "missing-fields", "dataset": "livejournal_e1"}
    record = topic.produce(invalid, meta={"fault_type": "invalid_missing_field"})
    assert record.value == invalid
    assert 0 <= record.partition < 2
    loaded = topic.read_all()
    assert loaded[0].value == invalid


def test_kafka_adapter_key_uses_relation_key_and_fallback():
    event = _event("evt-1", src=5, dst=9)
    assert partition_key_bytes(event) == relation_key(event).encode("utf-8")
    assert validate_kafka_event(event) is True
    invalid = {"event_id": "bad-endpoint", "dataset": "livejournal_e1", "src": -1}
    assert partition_key_bytes(invalid).startswith(b"invalid|")


def test_committed_result_bundle_is_valid_and_has_zero_differences():
    result = validate_result_bundle(RESULTS_DIR)
    assert result["valid"], result["errors"]
    summary = result["summary"]
    assert summary["status"] == "PASS"
    assert summary["graph_scope"] == "sample"
    assert summary["tag"] == "livejournal_e1"
    assert summary["reconciliation"]["total_differences"] == 0
    assert summary["checkpoint"]["local_verified"] is True
    assert summary["checkpoint"]["spark_restart_verified"] is True
    assert summary["kafka"]["mode"] == "kafka"
    assert summary["kafka"]["broker_used"] is True
    assert summary["streaming"]["spark"]["source"] == "spark_structured_streaming_kafka"
    assert summary["offset_replay"]["verified"] is True
    assert summary["offset_replay"]["transport"] == "kafka"
    checks = {item["name"]: item for item in result["reconciliation"]["checks"]}
    assert checks["kafka_offset_replay"]["status"] == "PASS"
    assert checks["spark_streaming_stop_restart"]["source"] == "kafka"
    commit_check = checks["commit_window_idempotency"]
    assert commit_check["status"] == "PASS"
    assert commit_check["verified"] is True
    assert commit_check["skipped_already_processed_offsets"] == commit_check["replayed_kafka_records"]
    assert commit_check["applied_events"] == 0
    assert commit_check["total_events_before"] == commit_check["total_events_after"]
    assert commit_check["duplicate_events_before"] == commit_check["duplicate_events_after"]
    assert (
        summary["checkpoint"]["processed_kafka_offsets_count"]
        == summary["stream_metrics"]["total_events"]
    )


def test_page_payload_and_top_rows():
    payload = load_page_payload("livejournal")
    assert payload is not None and payload["available"] is True
    assert payload["summary"]["module"] == "module_7_incremental_graph"
    assert payload["sources"][0] == "results/incremental/summary.json"
    assert load_page_payload("facebook") is None
    rows = load_top_degree_rows()
    assert len(rows) == 10
    assert rows[0]["total_degree"] >= rows[-1]["total_degree"]


def test_page_payload_fails_closed_on_missing_or_broken_files(tmp_path):
    assert load_page_payload("livejournal", results_dir=tmp_path) is None
    (tmp_path / "summary.json").write_text(json.dumps({"module": "wrong"}), encoding="utf-8")
    (tmp_path / "reconciliation.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "fault_scenarios.json").write_text("{}", encoding="utf-8")
    assert load_page_payload("livejournal", results_dir=tmp_path) is None
    (tmp_path / "summary.json").write_text('{"x": NaN}', encoding="utf-8")
    assert load_page_payload("livejournal", results_dir=tmp_path) is None
