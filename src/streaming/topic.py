# -*- coding: utf-8 -*-
"""本地文件版 Kafka Topic 替代实现（无 Kafka 环境时用于离线复现）。

保留 Kafka 的关键语义：topic、按关系键分区、分区内单调 offset、从指定位点重放。
它只用于本地实验和自动化测试；真实 Kafka 接入见 kafka_adapter.py。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.streaming.protocol import (
    partition_for_key,
    relation_key,
)


@dataclass(frozen=True)
class LocalTopicRecord:
    topic: str
    partition: int
    offset: int
    ingest_seq: int
    key: str
    value: dict[str, Any]
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "partition": self.partition,
            "offset": self.offset,
            "ingest_seq": self.ingest_seq,
            "key": self.key,
            "value": self.value,
            "meta": self.meta,
        }


def partition_key_for_raw(raw: Mapping[str, Any]) -> str:
    """为合法/非法事件生成兜底分区键，保证非法事件也能进入校验链路。"""
    try:
        dataset = raw.get("dataset")
        src = raw.get("src")
        dst = raw.get("dst")
        if (
            isinstance(dataset, str)
            and dataset
            and isinstance(src, int)
            and not isinstance(src, bool)
            and isinstance(dst, int)
            and not isinstance(dst, bool)
        ):
            return relation_key(dataset, src, dst)
    except Exception:
        pass
    event_id = raw.get("event_id")
    return f"invalid|{event_id if isinstance(event_id, str) else 'missing'}"


class LocalFileTopic:
    """追加写 JSONL 的分区 Topic；运行目录应位于 .env/ 等不进 Git 的位置。"""

    def __init__(self, root: Path | str, topic: str, partitions: int = 4) -> None:
        if not isinstance(partitions, int) or isinstance(partitions, bool) or partitions < 1:
            raise ValueError("partitions 必须是正整数")
        if not topic or "/" in topic or "\\" in topic:
            raise ValueError("topic 名称非法")
        self.root = Path(root) / topic
        self.topic = topic
        self.partitions = partitions
        self.root.mkdir(parents=True, exist_ok=True)
        self._next_offsets: dict[int, int] = {}
        self._next_seq = 0
        for partition in range(partitions):
            records = self._read_partition_records(partition)
            self._next_offsets[partition] = (
                max((record.offset for record in records), default=-1) + 1
            )
            self._next_seq = max(
                self._next_seq, max((record.ingest_seq for record in records), default=-1) + 1
            )

    def _partition_path(self, partition: int) -> Path:
        return self.root / f"partition-{partition:03d}.jsonl"

    def _read_partition_records(self, partition: int) -> list[LocalTopicRecord]:
        path = self._partition_path(partition)
        if not path.is_file():
            return []
        records: list[LocalTopicRecord] = []
        with open(path, "r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"topic 分区 {partition} 第 {line_no} 行不是合法 JSON"
                    ) from exc
                records.append(
                    LocalTopicRecord(
                        topic=payload["topic"],
                        partition=int(payload["partition"]),
                        offset=int(payload["offset"]),
                        ingest_seq=int(payload["ingest_seq"]),
                        key=str(payload["key"]),
                        value=payload["value"],
                        meta=dict(payload.get("meta") or {}),
                    )
                )
        return records

    def produce(
        self,
        raw_event: Mapping[str, Any],
        meta: Mapping[str, Any] | None = None,
    ) -> LocalTopicRecord:
        if not isinstance(raw_event, Mapping):
            raise TypeError("事件必须是 JSON 对象")
        key = partition_key_for_raw(raw_event)
        partition = partition_for_key(key, self.partitions)
        offset = self._next_offsets[partition]
        seq = self._next_seq
        envelope = {
            "topic": self.topic,
            "partition": partition,
            "offset": offset,
            "ingest_seq": seq,
            "key": key,
            "value": dict(raw_event),
            "meta": dict(meta or {}),
        }
        line = json.dumps(
            envelope,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        path = self._partition_path(partition)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
        self._next_offsets[partition] += 1
        self._next_seq += 1
        return LocalTopicRecord(
            topic=self.topic,
            partition=partition,
            offset=offset,
            ingest_seq=seq,
            key=key,
            value=dict(raw_event),
            meta=dict(meta or {}),
        )

    def produce_many(
        self,
        events: Iterable[Mapping[str, Any]],
        metas: Iterable[Mapping[str, Any]] | None = None,
    ) -> list[LocalTopicRecord]:
        meta_list = list(metas) if metas is not None else None
        records = []
        for index, event in enumerate(events):
            meta = meta_list[index] if meta_list is not None else {}
            records.append(self.produce(event, meta=meta))
        return records

    def read_partition(
        self, partition: int, start_offset: int = 0
    ) -> list[LocalTopicRecord]:
        if partition < 0 or partition >= self.partitions:
            raise ValueError("partition 越界")
        return [
            record
            for record in self._read_partition_records(partition)
            if record.offset >= start_offset
        ]

    def read_all(self) -> list[LocalTopicRecord]:
        """按注入顺序返回全部记录，便于批处理重放同一事件序列。"""
        records: list[LocalTopicRecord] = []
        for partition in range(self.partitions):
            records.extend(self._read_partition_records(partition))
        records.sort(key=lambda record: (record.ingest_seq, record.partition, record.offset))
        return records

    def read_from(self, offsets: Mapping[int, int]) -> list[LocalTopicRecord]:
        """按分区位点重放：每个分区读取 offset >= 指定值的记录。"""
        records: list[LocalTopicRecord] = []
        for partition in range(self.partitions):
            start_offset = int(offsets.get(partition, 0))
            records.extend(self.read_partition(partition, start_offset=start_offset))
        records.sort(key=lambda record: (record.ingest_seq, record.partition, record.offset))
        return records

    def next_offsets(self) -> dict[int, int]:
        return dict(sorted(self._next_offsets.items()))

    def partition_counts(self) -> dict[int, int]:
        return dict(sorted(self._next_offsets.items()))

    def total_records(self) -> int:
        return sum(self._next_offsets.values())
