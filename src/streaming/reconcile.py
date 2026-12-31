# -*- coding: utf-8 -*-
"""流式最终状态与同序列批处理重放的对账。"""
from __future__ import annotations

from typing import Any

from src.streaming.state import IncrementalGraphState


RECONCILIATION_FIELDS: tuple[tuple[str, str], ...] = (
    ("active_edges", "有效边数"),
    ("node_count", "节点数"),
    ("in_degree_sum", "入度总和"),
    ("out_degree_sum", "出度总和"),
    ("reciprocal_pairs", "互惠关系数"),
    ("community_internal_edges", "社区内部边数"),
    ("community_cross_edges", "跨社区边数"),
    ("duplicate_events", "重复事件计数"),
    ("stale_events", "过期事件计数"),
    ("invalid_events", "非法事件计数"),
    ("version_conflict_events", "版本冲突计数"),
)


def reconcile_states(
    stream_state: IncrementalGraphState,
    batch_state: IncrementalGraphState,
    stream_source: str = "stream",
) -> dict[str, Any]:
    """逐项比较流式状态和批处理基准；只有全部一致才返回 PASS。"""
    stream_metrics = stream_state.metrics()
    batch_metrics = batch_state.metrics()
    items: list[dict[str, Any]] = []
    total_differences = 0
    different_fields = 0

    for key, label in RECONCILIATION_FIELDS:
        stream_value = stream_metrics.get(key)
        batch_value = batch_metrics.get(key)
        comparable = (
            isinstance(stream_value, int)
            and not isinstance(stream_value, bool)
            and isinstance(batch_value, int)
            and not isinstance(batch_value, bool)
        )
        if comparable:
            difference = stream_value - batch_value
            passed = difference == 0
            total_differences += abs(difference)
        else:
            difference = None
            passed = stream_value is None and batch_value is None
            if not passed:
                total_differences += 1
        if not passed:
            different_fields += 1
        items.append(
            {
                "field": key,
                "label": label,
                "stream": stream_value,
                "batch": batch_value,
                "difference": difference,
                "status": "PASS" if passed else "FAIL",
            }
        )

    stream_digest = stream_metrics.get("state_digest")
    batch_digest = batch_metrics.get("state_digest")
    digest_passed = stream_digest == batch_digest
    if not digest_passed:
        total_differences += 1
        different_fields += 1
    items.append(
        {
            "field": "edge_state_digest",
            "label": "边状态摘要一致",
            "stream": stream_digest,
            "batch": batch_digest,
            "difference": 0 if digest_passed else 1,
            "status": "PASS" if digest_passed else "FAIL",
        }
    )

    status = "PASS" if total_differences == 0 and different_fields == 0 else "FAIL"
    return {
        "stream_source": stream_source,
        "batch_source": "batch_replay_same_event_sequence",
        "items": items,
        "different_fields": different_fields,
        "total_differences": total_differences,
        "status": status,
        "stream_metrics": stream_metrics,
        "batch_metrics": batch_metrics,
    }


def summarize_reconciliation(report: dict[str, Any]) -> dict[str, Any]:
    """得到页面/摘要用的精简版本。"""
    return {
        "stream_source": report.get("stream_source"),
        "batch_source": report.get("batch_source"),
        "different_fields": report.get("different_fields"),
        "total_differences": report.get("total_differences"),
        "status": report.get("status"),
        "items": report.get("items", []),
    }
