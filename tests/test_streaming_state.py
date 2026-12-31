# -*- coding: utf-8 -*-
"""模块 7 状态机、Checkpoint、对账与故障场景测试。"""
from __future__ import annotations

import json

import pytest

from src.streaming.checkpoint import (
    CheckpointCorruptionError,
    CheckpointManager,
    CheckpointNotFoundError,
)
from src.streaming.fault_scenarios import build_fault_scenario
from src.streaming.protocol import make_event
from src.streaming.reconcile import RECONCILIATION_FIELDS, reconcile_states
from src.streaming.state import IncrementalGraphState, StateSnapshotError

EDGES = [(1, 2), (2, 1), (2, 3)]
COMMUNITY = {1: "A", 2: "A", 3: "B"}


def _state():
    return IncrementalGraphState.from_baseline("test_graph", EDGES, COMMUNITY)


def _event(event_id, operation, src, dst, version, step=0):
    return make_event(
        event_id=event_id,
        dataset="test_graph",
        operation=operation,
        src=src,
        dst=dst,
        version=version,
        event_time=f"2026-01-01T00:00:{step:02d}Z",
    )


def test_baseline_metrics_degrees_reciprocity_and_community():
    state = _state()
    metrics = state.metrics()
    assert metrics["active_edges"] == 3
    assert metrics["node_count"] == 3
    assert metrics["in_degree_sum"] == 3
    assert metrics["out_degree_sum"] == 3
    assert metrics["reciprocal_pairs"] == 1
    assert metrics["community_internal_edges"] == 2
    assert metrics["community_cross_edges"] == 1
    assert state.in_degree == {1: 1, 2: 1, 3: 1}
    assert state.out_degree == {1: 1, 2: 2}


def test_duplicate_delete_stale_and_newer_version():
    state = _state()
    add_existing = _event("add-existing", "add", 1, 2, 1, 0)
    result = state.apply_event(add_existing)
    assert result["status"] == "accepted"
    assert result["state_change"] == "version_updated"
    assert state.apply_event(dict(add_existing))["status"] == "duplicate"

    delete_edge = _event("delete-1", "delete", 1, 2, 2, 1)
    result = state.apply_event(delete_edge)
    assert result["status"] == "accepted"
    assert result["state_change"] == "deactivated"
    assert state.metrics()["active_edges"] == 2
    assert state.metrics()["reciprocal_pairs"] == 0
    assert state.metrics()["community_internal_edges"] == 1
    assert state.apply_event(dict(delete_edge))["status"] == "duplicate"

    stale = state.apply_event(_event("old-add", "add", 1, 2, 1, 2))
    assert stale["status"] == "stale"
    assert state.edges[(1, 2)].active is False
    assert state.edges[(1, 2)].tombstone is True

    newer = state.apply_event(_event("new-add", "add", 1, 2, 3, 3))
    assert newer["status"] == "accepted"
    assert newer["state_change"] == "activated"
    assert state.metrics()["active_edges"] == 3
    assert state.metrics()["reciprocal_pairs"] == 1
    assert state.metrics()["tombstone_count"] == 0


def test_delete_before_add_and_same_version_conflict():
    state = _state()
    delete_first = state.apply_event(_event("del-first", "delete", 3, 1, 2, 0))
    assert delete_first["status"] == "accepted"
    assert delete_first["state_change"] == "tombstone_recorded"
    assert state.metrics()["active_edges"] == 3
    assert state.edges[(3, 1)].tombstone is True

    old_add = state.apply_event(_event("old-add", "add", 3, 1, 1, 1))
    assert old_add["status"] == "stale"
    assert state.edges[(3, 1)].active is False

    new_add = state.apply_event(_event("new-add", "add", 3, 1, 3, 2))
    assert new_add["status"] == "accepted"
    assert new_add["state_change"] == "activated"
    assert state.metrics()["active_edges"] == 4

    first_v5 = state.apply_event(_event("conflict-a", "add", 3, 2, 5, 3))
    assert first_v5["status"] == "accepted"
    conflict = state.apply_event(_event("conflict-b", "delete", 3, 2, 5, 4))
    assert conflict["status"] == "version_conflict"
    assert state.edges[(3, 2)].active is True
    assert state.metrics()["version_conflict_events"] == 1


def test_reciprocity_increments_and_decrements():
    state = _state()
    add_reverse = state.apply_event(_event("add-reverse", "add", 3, 2, 1, 0))
    assert add_reverse["status"] == "accepted"
    assert state.metrics()["reciprocal_pairs"] == 2
    assert state.metrics()["active_edges"] == 4

    delete_reverse = state.apply_event(_event("delete-reverse", "delete", 3, 2, 2, 1))
    assert delete_reverse["status"] == "accepted"
    assert state.metrics()["reciprocal_pairs"] == 1
    assert state.metrics()["active_edges"] == 3
    assert state.metrics()["in_degree_sum"] == 3
    assert state.metrics()["out_degree_sum"] == 3


def test_invalid_events_do_not_change_state():
    state = _state()
    before = state.metrics()
    invalid_missing = _event("bad-1", "add", 1, 3, 1)
    invalid_missing.pop("version")
    result = state.apply_event(invalid_missing)
    assert result["status"] == "invalid"
    assert "MISSING_FIELD:version" in result["errors"]
    assert state.apply_event(_event("bad-2", "add", -1, 3, 1))["status"] == "invalid"
    assert state.apply_event(_event("bad-3", "add", 1, 1, 1))["status"] == "invalid"
    wrong_dataset = _event("bad-4", "add", 1, 3, 1)
    wrong_dataset["dataset"] = "other_dataset"
    assert state.apply_event(wrong_dataset)["status"] == "invalid"
    after = state.metrics()
    assert after["active_edges"] == before["active_edges"]
    assert after["node_count"] == before["node_count"]
    assert after["invalid_events"] == 4
    assert after["valid_events"] == 0


def test_order_of_valid_versioned_events_does_not_change_final_edge_state():
    events = [
        _event("delete-v2", "delete", 3, 1, 2, 0),
        _event("add-v3", "add", 3, 1, 3, 1),
    ]
    first = _state()
    for event in events:
        first.apply_event(event)
    second = _state()
    for event in reversed(events):
        second.apply_event(event)
    assert first.edges[(3, 1)].version == 3
    assert first.edges[(3, 1)].active is True
    assert first.edge_state_digest() == second.edge_state_digest()
    assert first.metrics()["active_edges"] == second.metrics()["active_edges"]
    assert first.metrics()["in_degree_sum"] == second.metrics()["in_degree_sum"]


def test_snapshot_roundtrip_preserves_state_and_continues_updates():
    state = _state()
    state.apply_event(_event("add-1", "add", 1, 3, 1, 0))
    state.apply_event(_event("del-1", "delete", 2, 1, 2, 1))
    snapshot = state.to_snapshot(batch_id=3, metadata={"phase": "test"})
    restored = IncrementalGraphState.from_snapshot(snapshot)
    assert restored.metrics() == state.metrics()
    assert restored.edge_state_digest() == state.edge_state_digest()
    result = restored.apply_event(_event("add-after", "add", 2, 1, 3, 2))
    assert result["status"] == "accepted"
    assert restored.metrics()["active_edges"] == state.metrics()["active_edges"] + 1


def test_snapshot_tampering_raises():
    state = _state()
    snapshot = state.to_snapshot()
    snapshot["state_digest"] = "0" * 64
    with pytest.raises(StateSnapshotError):
        IncrementalGraphState.from_snapshot(snapshot)


def test_checkpoint_save_load_corruption_and_missing(tmp_path):
    manager = CheckpointManager(tmp_path / "ckpt")
    with pytest.raises(CheckpointNotFoundError):
        manager.read_manifest()
    state = _state()
    state.apply_event(_event("add-1", "add", 1, 3, 1, 0))
    manifest = manager.save(state, batch_id=0, metadata={"phase": "before_stop"})
    assert manifest["batch_id"] == 0
    restored, loaded_manifest = manager.load_with_manifest()
    assert loaded_manifest["state_digest"] == manifest["state_digest"]
    assert restored.edge_state_digest() == state.edge_state_digest()
    assert not (manager.checkpoint_dir / "state.json.gz.tmp").exists()

    # 损坏压缩快照后必须拒绝恢复
    manager.state_path.write_bytes(b"broken-checkpoint")
    with pytest.raises(CheckpointCorruptionError):
        manager.load()


def test_reconcile_pass_and_detects_difference():
    batch = _state()
    for event in [
        _event("add-1", "add", 1, 3, 1, 0),
        _event("del-1", "delete", 1, 2, 2, 1),
    ]:
        batch.apply_event(event)
    stream_snapshot = batch.to_snapshot()
    stream = IncrementalGraphState.from_snapshot(stream_snapshot)
    report = reconcile_states(stream, batch)
    assert report["status"] == "PASS"
    assert report["total_differences"] == 0
    assert report["different_fields"] == 0
    fields = {item["field"] for item in report["items"]}
    assert {field for field, _ in RECONCILIATION_FIELDS} <= fields
    assert "edge_state_digest" in fields

    changed = IncrementalGraphState.from_snapshot(stream_snapshot)
    changed.apply_event(_event("extra-add", "add", 3, 1, 1, 2))
    failed = reconcile_states(changed, batch)
    assert failed["status"] == "FAIL"
    assert failed["total_differences"] > 0


def test_fault_scenario_covers_required_categories_on_small_graph():
    edges = [(index, index + 1) for index in range(1, 14)]
    edges += [(index + 1, index) for index in range(1, 5)]
    scenario = build_fault_scenario(edges, dataset="test_graph")
    events = scenario["events"]
    metas = scenario["records"]
    assert scenario["total_events"] == len(events) == len(metas)
    assert scenario["total_events"] >= 25
    categories = set(scenario["coverage"])
    for required in (
        "same_add_repeated",
        "same_delete_repeated",
        "delete_before_add",
        "old_version_late",
        "out_of_order_merge",
        "delete_tombstone",
        "reciprocity_change",
        "invalid_endpoint_or_missing_field",
    ):
        assert required in categories

    state = IncrementalGraphState.from_baseline("test_graph", edges, {})
    for raw, meta in zip(events, metas):
        if meta["expected_status"] != "invalid":
            assert raw["is_synthetic"] is True
        result = state.apply_event(raw)
        assert result["status"] == meta["expected_status"]
    assert state.metrics()["duplicate_events"] == 2
    assert state.metrics()["stale_events"] >= 3
    assert state.metrics()["invalid_events"] >= 8
    assert state.metrics()["version_conflict_events"] == 1
    assert state.metrics()["in_degree_sum"] == state.metrics()["active_edges"]
    assert (
        state.metrics()["community_internal_edges"]
        + state.metrics()["community_cross_edges"]
        == state.metrics()["active_edges"]
    )
