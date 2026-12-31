# -*- coding: utf-8 -*-
"""增量图状态机：事件去重、按版本合并、tombstone、度数和固定社区计数。

状态机保持与到达顺序无关的“最终边状态”：同一关系只接受更高 version 的事件，
旧版本不会覆盖新版本；删除事件写入 tombstone，而不是删除事件记录本身。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from src.streaming import MODULE_ID, PROTOCOL_VERSION
from src.streaming.protocol import relation_key, validate_event


class StateSnapshotError(ValueError):
    """Checkpoint 快照结构或摘要不一致。"""


@dataclass(slots=True)
class EdgeState:
    version: int
    active: bool
    tombstone: bool
    event_id: str
    event_time: str | None = None


_COUNTER_NAMES = (
    "total_events",
    "valid_events",
    "invalid_events",
    "duplicate_events",
    "stale_events",
    "version_conflict_events",
    "accepted_events",
    "accepted_adds",
    "accepted_deletes",
)


class IncrementalGraphState:
    """有向关系增量状态；固定社区归属只用于内部/跨社区边精确计数。"""

    def __init__(
        self,
        dataset: str,
        community_by_node: Mapping[int, str] | None = None,
        community_available: bool | None = None,
    ) -> None:
        self.dataset = dataset
        self.community_available = (
            community_by_node is not None
            if community_available is None
            else bool(community_available)
        )
        self.community_by_node: dict[int, str] = {
            int(node): str(group)
            for node, group in (community_by_node or {}).items()
        }

        self.edges: dict[tuple[int, int], EdgeState] = {}
        self.seen_event_ids: set[str] = set()
        # Kafka 传输层位点账本：与边状态/计数一起原子保存。若状态快照已落盘
        # 但 Spark 尚未提交 offset 就崩溃，重启后 Spark 会重放同一批 Kafka
        # 记录；命中账本时在进入状态机前直接跳过，确保 total_events 和
        # duplicate_events 不会因提交窗口重放而二次增长。
        self.processed_kafka_offsets: dict[int, set[int]] = {}
        self.in_degree: dict[int, int] = {}
        self.out_degree: dict[int, int] = {}
        self.active_nodes: set[int] = set()
        self.reciprocal_pairs: set[tuple[int, int]] = set()
        self.active_edges = 0
        self.tombstone_count = 0
        self.community_internal_edges = 0
        self.community_cross_edges = 0

        self.total_events = 0
        self.valid_events = 0
        self.invalid_events = 0
        self.duplicate_events = 0
        self.stale_events = 0
        self.version_conflict_events = 0
        self.accepted_events = 0
        self.accepted_adds = 0
        self.accepted_deletes = 0
        self.invalid_by_reason: dict[str, int] = {}

        self.base_active_edges = 0

    # ------------------------------------------------------------------
    # 基线初始化
    # ------------------------------------------------------------------
    @classmethod
    def from_baseline(
        cls,
        dataset: str,
        edges: Iterable[tuple[int, int]],
        community_by_node: Mapping[int, str] | None = None,
    ) -> "IncrementalGraphState":
        state = cls(dataset, community_by_node=community_by_node)
        seen: set[tuple[int, int]] = set()
        for raw_src, raw_dst in edges:
            if not isinstance(raw_src, int) or isinstance(raw_src, bool):
                raise ValueError("基线边 src 必须是整数")
            if not isinstance(raw_dst, int) or isinstance(raw_dst, bool):
                raise ValueError("基线边 dst 必须是整数")
            src, dst = int(raw_src), int(raw_dst)
            if src < 0 or dst < 0:
                raise ValueError("基线边端点不能为负")
            if src == dst:
                raise ValueError("基线边不能包含自环")
            if (src, dst) in seen:
                continue
            seen.add((src, dst))
            state._activate_edge(src, dst)
            state.edges[(src, dst)] = EdgeState(
                version=0,
                active=True,
                tombstone=False,
                event_id="baseline",
                event_time=None,
            )
        state.base_active_edges = state.active_edges
        return state

    # ------------------------------------------------------------------
    # 基础计数维护
    # ------------------------------------------------------------------
    def _community_label(self, node: int) -> str | None:
        if not self.community_available:
            return None
        return self.community_by_node.get(node, f"__unassigned__:{node}")

    def _community_kind(self, src: int, dst: int) -> str | None:
        if not self.community_available:
            return None
        return (
            "internal"
            if self._community_label(src) == self._community_label(dst)
            else "cross"
        )

    def _is_active(self, src: int, dst: int) -> bool:
        edge = self.edges.get((src, dst))
        return bool(edge and edge.active)

    def _activate_edge(self, src: int, dst: int) -> None:
        self.out_degree[src] = self.out_degree.get(src, 0) + 1
        self.in_degree[dst] = self.in_degree.get(dst, 0) + 1
        self.active_nodes.add(src)
        self.active_nodes.add(dst)
        self.active_edges += 1

        if self._is_active(dst, src):
            self.reciprocal_pairs.add((min(src, dst), max(src, dst)))

        kind = self._community_kind(src, dst)
        if kind == "internal":
            self.community_internal_edges += 1
        elif kind == "cross":
            self.community_cross_edges += 1

    def _deactivate_edge(self, src: int, dst: int) -> None:
        out_value = self.out_degree.get(src, 0) - 1
        in_value = self.in_degree.get(dst, 0) - 1
        if out_value < 0 or in_value < 0:
            raise RuntimeError("状态计数出现负值，增量状态已损坏")
        if out_value:
            self.out_degree[src] = out_value
        else:
            self.out_degree.pop(src, None)
        if in_value:
            self.in_degree[dst] = in_value
        else:
            self.in_degree.pop(dst, None)
        if not self.out_degree.get(src) and not self.in_degree.get(src):
            self.active_nodes.discard(src)
        if not self.out_degree.get(dst) and not self.in_degree.get(dst):
            self.active_nodes.discard(dst)
        self.active_edges -= 1

        if self._is_active(dst, src):
            self.reciprocal_pairs.discard((min(src, dst), max(src, dst)))

        kind = self._community_kind(src, dst)
        if kind == "internal":
            self.community_internal_edges -= 1
        elif kind == "cross":
            self.community_cross_edges -= 1

    # ------------------------------------------------------------------
    # 事件应用
    # ------------------------------------------------------------------
    def apply_event(self, raw_event: Any, fault_type: str | None = None) -> dict[str, Any]:
        """应用一条事件并返回结果；非法事件不会污染当前状态。"""
        self.total_events += 1
        validation = validate_event(raw_event, allowed_datasets=(self.dataset,))
        if not validation.valid or validation.event is None:
            self.invalid_events += 1
            for code in validation.errors:
                self.invalid_by_reason[code] = self.invalid_by_reason.get(code, 0) + 1
            raw_id = raw_event.get("event_id") if isinstance(raw_event, Mapping) else None
            return {
                "event_id": raw_id if isinstance(raw_id, str) else None,
                "status": "invalid",
                "state_change": "none",
                "errors": list(validation.errors),
                "fault_type": fault_type,
            }

        self.valid_events += 1
        event = validation.event
        event_id = event["event_id"]
        if event_id in self.seen_event_ids:
            self.duplicate_events += 1
            return {
                "event_id": event_id,
                "status": "duplicate",
                "state_change": "none",
                "errors": [],
                "fault_type": fault_type,
            }

        # 第一次出现的合法 event_id 即进入去重集合；即使该事件因版本过期被忽略，
        # 后续重放同一 event_id 也只能计为重复事件。
        self.seen_event_ids.add(event_id)

        src, dst = event["src"], event["dst"]
        operation = event["operation"]
        version = event["version"]
        key = (src, dst)
        current = self.edges.get(key)
        current_version = current.version if current is not None else -1

        if version < current_version:
            self.stale_events += 1
            return {
                "event_id": event_id,
                "status": "stale",
                "state_change": "none",
                "errors": ["OLD_VERSION"],
                "fault_type": fault_type,
                "relation_key": relation_key(event),
                "incoming_version": version,
                "current_version": current_version,
            }

        if version == current_version:
            # event_id 不同但版本号相同：协议要求版本递增，按冲突拒绝，不能覆盖。
            self.version_conflict_events += 1
            return {
                "event_id": event_id,
                "status": "version_conflict",
                "state_change": "none",
                "errors": ["SAME_VERSION_CONFLICT"],
                "fault_type": fault_type,
                "relation_key": relation_key(event),
                "incoming_version": version,
                "current_version": current_version,
            }

        self.accepted_events += 1
        desired_active = operation == "add"
        if desired_active:
            self.accepted_adds += 1
        else:
            self.accepted_deletes += 1

        if current is None:
            if desired_active:
                self._activate_edge(src, dst)
                state_change = "activated"
                active = True
            else:
                state_change = "tombstone_recorded"
                active = False
                self.tombstone_count += 1
            self.edges[key] = EdgeState(
                version=version,
                active=active,
                tombstone=not active,
                event_id=event_id,
                event_time=event["event_time"],
            )
        else:
            was_active = current.active
            if was_active and not desired_active:
                self._deactivate_edge(src, dst)
                state_change = "deactivated"
                self.tombstone_count += 1
            elif not was_active and desired_active:
                self._activate_edge(src, dst)
                state_change = "activated"
                self.tombstone_count -= 1
            else:
                state_change = "version_updated"
            current.version = version
            current.active = desired_active
            current.tombstone = not desired_active
            current.event_id = event_id
            current.event_time = event["event_time"]

        return {
            "event_id": event_id,
            "status": "accepted",
            "state_change": state_change,
            "errors": [],
            "fault_type": fault_type,
            "relation_key": relation_key(event),
            "version": version,
            "operation": operation,
        }

    def apply_batch(self, events: Iterable[Any]) -> list[dict[str, Any]]:
        return [self.apply_event(event) for event in events]

    # ------------------------------------------------------------------
    # Kafka 已处理位点账本（提交窗口幂等）
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_kafka_position(partition: Any, offset: Any) -> tuple[int, int]:
        if not isinstance(partition, int) or isinstance(partition, bool) or partition < 0:
            raise ValueError("Kafka partition 必须是非负整数")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("Kafka offset 必须是非负整数")
        return int(partition), int(offset)

    def is_kafka_offset_processed(self, partition: int, offset: int) -> bool:
        partition, offset = self._validate_kafka_position(partition, offset)
        return offset in self.processed_kafka_offsets.get(partition, set())

    def mark_kafka_offset_processed(self, partition: int, offset: int) -> None:
        partition, offset = self._validate_kafka_position(partition, offset)
        self.processed_kafka_offsets.setdefault(partition, set()).add(offset)

    def processed_kafka_offset_count(self) -> int:
        return sum(len(offsets) for offsets in self.processed_kafka_offsets.values())

    def processed_kafka_offsets_snapshot(self) -> dict[str, list[int]]:
        return {
            str(partition): sorted(offsets)
            for partition, offsets in sorted(self.processed_kafka_offsets.items())
        }

    # ------------------------------------------------------------------
    # 指标与快照
    # ------------------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        in_sum = sum(self.in_degree.values())
        out_sum = sum(self.out_degree.values())
        return {
            "active_edges": self.active_edges,
            "node_count": len(self.active_nodes),
            "in_degree_sum": in_sum,
            "out_degree_sum": out_sum,
            "reciprocal_pairs": len(self.reciprocal_pairs),
            "reciprocal_edges": len(self.reciprocal_pairs) * 2,
            "community_status": (
                "available" if self.community_available else "unavailable"
            ),
            "community_internal_edges": (
                self.community_internal_edges if self.community_available else None
            ),
            "community_cross_edges": (
                self.community_cross_edges if self.community_available else None
            ),
            "recorded_relations": len(self.edges),
            "tombstone_count": self.tombstone_count,
            "base_active_edges": self.base_active_edges,
            "total_events": self.total_events,
            "valid_events": self.valid_events,
            "invalid_events": self.invalid_events,
            "duplicate_events": self.duplicate_events,
            "stale_events": self.stale_events,
            "version_conflict_events": self.version_conflict_events,
            "accepted_events": self.accepted_events,
            "accepted_adds": self.accepted_adds,
            "accepted_deletes": self.accepted_deletes,
            "invalid_by_reason": dict(sorted(self.invalid_by_reason.items())),
            "state_digest": self.edge_state_digest(),
        }

    def edge_state_digest(self) -> str:
        digest = hashlib.sha256()
        for (src, dst) in sorted(self.edges):
            edge = self.edges[(src, dst)]
            line = (
                f"{src},{dst},{edge.version},{1 if edge.active else 0},"
                f"{1 if edge.tombstone else 0},{edge.event_id}\n"
            )
            digest.update(line.encode("utf-8"))
        return digest.hexdigest()

    def to_snapshot(
        self,
        batch_id: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        edges = []
        for (src, dst) in sorted(self.edges):
            edge = self.edges[(src, dst)]
            edges.append(
                [
                    src,
                    dst,
                    edge.version,
                    bool(edge.active),
                    bool(edge.tombstone),
                    edge.event_id,
                    edge.event_time,
                ]
            )
        return {
            "schema_version": PROTOCOL_VERSION,
            "module": MODULE_ID,
            "dataset": self.dataset,
            "batch_id": batch_id,
            "community_available": bool(self.community_available),
            "community_labels": (
                {str(node): group for node, group in sorted(self.community_by_node.items())}
                if self.community_available
                else {}
            ),
            "edges": edges,
            "seen_event_ids": sorted(self.seen_event_ids),
            "processed_kafka_offsets": self.processed_kafka_offsets_snapshot(),
            "counters": {
                "active_edges": self.active_edges,
                "tombstone_count": self.tombstone_count,
                "base_active_edges": self.base_active_edges,
                **{name: int(getattr(self, name)) for name in _COUNTER_NAMES},
                "invalid_by_reason": dict(sorted(self.invalid_by_reason.items())),
            },
            "metrics": self.metrics(),
            "state_digest": self.edge_state_digest(),
            "metadata": dict(metadata or {}),
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "IncrementalGraphState":
        if not isinstance(snapshot, Mapping):
            raise StateSnapshotError("快照不是 JSON 对象")
        if snapshot.get("schema_version") != PROTOCOL_VERSION:
            raise StateSnapshotError("快照 schema_version 不兼容")
        if snapshot.get("module") != MODULE_ID:
            raise StateSnapshotError("快照 module 不匹配")
        dataset = snapshot.get("dataset")
        if not isinstance(dataset, str) or not dataset:
            raise StateSnapshotError("快照缺少 dataset")

        community_available = bool(snapshot.get("community_available"))
        labels_raw = snapshot.get("community_labels") or {}
        if not isinstance(labels_raw, Mapping):
            raise StateSnapshotError("community_labels 结构错误")
        try:
            labels = {int(node): str(group) for node, group in labels_raw.items()}
        except (TypeError, ValueError) as exc:
            raise StateSnapshotError("community_labels 节点 ID 非法") from exc

        state = cls(
            dataset=dataset,
            community_by_node=labels if community_available else None,
            community_available=community_available,
        )

        rows = snapshot.get("edges")
        if not isinstance(rows, list):
            raise StateSnapshotError("快照 edges 必须是列表")
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != 7:
                raise StateSnapshotError("快照 edge 行字段数错误")
            src, dst, version, active, tombstone, event_id, event_time = row
            if (
                not isinstance(src, int)
                or isinstance(src, bool)
                or not isinstance(dst, int)
                or isinstance(dst, bool)
                or src < 0
                or dst < 0
                or src == dst
            ):
                raise StateSnapshotError("快照 edge 端点非法")
            if not isinstance(version, int) or isinstance(version, bool) or version < 0:
                raise StateSnapshotError("快照 edge version 非法")
            if not isinstance(active, bool) or not isinstance(tombstone, bool):
                raise StateSnapshotError("快照 edge active/tombstone 必须是布尔值")
            if active and tombstone:
                raise StateSnapshotError("快照 edge 不能同时 active 和 tombstone")
            if not isinstance(event_id, str) or not event_id:
                raise StateSnapshotError("快照 edge event_id 非法")
            if (src, dst) in state.edges:
                raise StateSnapshotError("快照 edge 重复")
            if active:
                state._activate_edge(src, dst)
            else:
                state.tombstone_count += 1
            state.edges[(src, dst)] = EdgeState(
                version=version,
                active=active,
                tombstone=tombstone,
                event_id=event_id,
                event_time=event_time,
            )

        seen_ids = snapshot.get("seen_event_ids")
        if not isinstance(seen_ids, list) or not all(
            isinstance(item, str) for item in seen_ids
        ):
            raise StateSnapshotError("seen_event_ids 结构错误")
        state.seen_event_ids = set(seen_ids)

        processed_offsets = snapshot.get("processed_kafka_offsets") or {}
        if not isinstance(processed_offsets, Mapping):
            raise StateSnapshotError("processed_kafka_offsets 结构错误")
        for partition_key, offsets_raw in processed_offsets.items():
            try:
                partition = int(partition_key)
            except (TypeError, ValueError) as exc:
                raise StateSnapshotError(
                    "processed_kafka_offsets 分区号非法"
                ) from exc
            if partition < 0 or not isinstance(offsets_raw, list):
                raise StateSnapshotError("processed_kafka_offsets 分区内容非法")
            clean_offsets: set[int] = set()
            for offset in offsets_raw:
                if (
                    not isinstance(offset, int)
                    or isinstance(offset, bool)
                    or offset < 0
                ):
                    raise StateSnapshotError("processed_kafka_offsets offset 非法")
                clean_offsets.add(int(offset))
            state.processed_kafka_offsets[partition] = clean_offsets

        counters = snapshot.get("counters")
        if not isinstance(counters, Mapping):
            raise StateSnapshotError("counters 结构错误")
        for name in _COUNTER_NAMES:
            value = counters.get(name, 0)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StateSnapshotError(f"计数器 {name} 非法")
            setattr(state, name, value)
        reasons = counters.get("invalid_by_reason", {})
        if not isinstance(reasons, Mapping):
            raise StateSnapshotError("invalid_by_reason 结构错误")
        state.invalid_by_reason = {
            str(key): int(value)
            for key, value in reasons.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        }
        base_active = counters.get("base_active_edges", state.active_edges)
        if isinstance(base_active, int) and not isinstance(base_active, bool):
            state.base_active_edges = base_active

        # 用重建后的状态重算摘要，避免信任快照中的旧摘要字段。
        expected_digest = state.edge_state_digest()
        if snapshot.get("state_digest") != expected_digest:
            raise StateSnapshotError("state_digest 校验失败")
        active_counter = counters.get("active_edges", state.active_edges)
        tombstone_counter = counters.get("tombstone_count", state.tombstone_count)
        if active_counter != state.active_edges or tombstone_counter != state.tombstone_count:
            raise StateSnapshotError("快照计数与边状态不一致")
        return state


def snapshot_json_bytes(snapshot: Mapping[str, Any]) -> bytes:
    """统一快照 JSON 编码，禁止 NaN/Infinity。"""
    text = json.dumps(
        dict(snapshot),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return text.encode("utf-8")
