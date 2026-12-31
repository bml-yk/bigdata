# -*- coding: utf-8 -*-
"""模块 7 事件协议、分区键与校验测试。"""
from __future__ import annotations

import pytest

from src.streaming.protocol import (
    canonical_event_json,
    make_event,
    partition_for_event,
    partition_for_key,
    protocol_metadata,
    relation_key,
    validate_event,
)


def _event(**overrides):
    payload = make_event(
        event_id="evt-001",
        dataset="livejournal_e1",
        operation="add",
        src=10,
        dst=20,
        version=1,
        event_time="2026-01-01T00:00:00Z",
    )
    payload.update(overrides)
    return payload


def test_valid_event_is_normalized_and_time_standardized():
    payload = _event(event_time="2026-01-01T00:00:00+00:00")
    result = validate_event(payload)
    assert result.valid
    assert result.event is not None
    assert result.event["event_time"] == "2026-01-01T00:00:00.000Z"
    assert result.event["is_synthetic"] is True


@pytest.mark.parametrize(
    "mutate, expected_code",
    [
        (lambda e: e.pop("version"), "MISSING_FIELD:version"),
        (lambda e: e.pop("event_id"), "MISSING_FIELD:event_id"),
        (lambda e: e.__setitem__("operation", "update"), "INVALID_OPERATION"),
        (lambda e: e.__setitem__("src", -1), "INVALID_SRC"),
        (lambda e: e.__setitem__("src", "10"), "INVALID_SRC"),
        (lambda e: e.__setitem__("dst", True), "INVALID_DST"),
        (lambda e: e.__setitem__("dst", e["src"]), "SELF_LOOP"),
        (lambda e: e.__setitem__("version", 0), "INVALID_VERSION"),
        (lambda e: e.__setitem__("event_time", "2026/01/01 00:00:00"), "INVALID_EVENT_TIME"),
        (lambda e: e.__setitem__("is_synthetic", False), "IS_SYNTHETIC_MUST_BE_TRUE"),
        (lambda e: e.__setitem__("dataset", "twitter"), "UNSUPPORTED_DATASET"),
        (lambda e: e.__setitem__("event_id", "bad id with space"), "INVALID_EVENT_ID"),
    ],
)
def test_invalid_event_errors(mutate, expected_code):
    payload = _event()
    mutate(payload)
    result = validate_event(payload)
    assert not result.valid
    assert expected_code in result.errors
    assert result.event is None


def test_non_object_event_is_rejected():
    assert validate_event(["not", "a", "dict"]).errors == ("NOT_AN_OBJECT",)


def test_relation_key_is_directed_and_stable():
    forward = _event()
    reverse = _event(event_id="evt-002", src=20, dst=10)
    assert relation_key(forward) == "livejournal_e1|10|20"
    assert relation_key(reverse) == "livejournal_e1|20|10"
    assert relation_key(forward) != relation_key(reverse)


def test_partition_is_deterministic_and_handles_invalid_events():
    event = _event()
    key = relation_key(event)
    assert partition_for_key(key, 4) == partition_for_key(key, 4)
    assert partition_for_event(event, 4) == partition_for_key(key, 4)
    invalid_event = {"event_id": "missing-endpoints", "dataset": "livejournal_e1"}
    part = partition_for_event(invalid_event, 4)
    assert 0 <= part < 4
    assert part == partition_for_event(dict(invalid_event), 4)
    with pytest.raises(ValueError):
        partition_for_key(key, 0)


def test_canonical_json_and_protocol_metadata():
    event = _event()
    assert canonical_event_json(event) == canonical_event_json(dict(reversed(list(event.items()))))
    metadata = protocol_metadata()
    assert metadata["module"] == "module_7_incremental_graph"
    assert metadata["synthetic_flag_required"] is True
    assert "event_id" in metadata["event_fields"]
