# -*- coding: utf-8 -*-
"""真实 Kafka 接入适配器（懒加载 kafka-python，不阻塞无 Kafka 环境）。

模块 7 正式实验使用该适配器连接本地 Apache Kafka KRaft broker：事件以
``dataset|src|dst`` 作为 Kafka record key 写入 topic，Spark Structured Streaming
通过 ``spark-sql-kafka-0-10`` 连接器从同一 topic 消费；批处理重放使用同一
Kafka consumer 从指定位点显式 seek 读取，用于验证 Kafka 位点重放。

没有 Kafka broker 的环境（例如 CI 单元测试）仍可使用 ``topic.LocalFileTopic``
完成离线状态机测试；正式结果包只有在真实 Kafka 模式通过时才标记 ``PASS``。
"""
from __future__ import annotations

import json
import time
from typing import Any, Mapping

from src.streaming.protocol import relation_key, validate_event
from src.streaming.topic import partition_key_for_raw


class KafkaUnavailableError(RuntimeError):
    """未安装 kafka-python 或 Kafka 客户端不可用。"""


def partition_key_bytes(raw_event: Mapping[str, Any]) -> bytes:
    """Kafka record key：合法事件为 dataset|src|dst，非法事件走兜底键。"""
    return partition_key_for_raw(raw_event).encode("utf-8")


def _import_kafka():
    try:
        import kafka  # type: ignore
    except ImportError as exc:  # pragma: no cover - 取决于本机依赖
        raise KafkaUnavailableError(
            "未安装 kafka-python；请执行 "
            ".venv\\Scripts\\python.exe -m pip install kafka-python==2.0.2，"
            "或使用 --source local 进行离线状态机测试。"
        ) from exc
    return kafka


def ensure_topic(
    bootstrap_servers: str,
    topic: str,
    partitions: int = 4,
    replication_factor: int = 1,
    client_id: str = "module7-admin",
) -> dict[str, Any]:
    """创建（或复用）指定分区数的 Kafka topic，返回 topic 元信息。"""
    if not topic or "/" in topic or "\\" in topic:
        raise ValueError("topic 名称非法")
    if not isinstance(partitions, int) or isinstance(partitions, bool) or partitions < 1:
        raise ValueError("partitions 必须是正整数")
    _import_kafka()
    from kafka.admin import KafkaAdminClient, NewTopic  # type: ignore

    admin = KafkaAdminClient(
        bootstrap_servers=bootstrap_servers,
        client_id=client_id,
        request_timeout_ms=15000,
    )
    try:
        existing = set(admin.list_topics())
        if topic in existing:
            descriptions = admin.describe_topics([topic])
            description = descriptions[0] if isinstance(descriptions, list) else descriptions
            current_partitions = len(description.get("partitions") or [])
            if current_partitions != partitions:
                raise ValueError(
                    f"Kafka topic {topic} 已有 {current_partitions} 个分区，"
                    f"与期望的 {partitions} 个分区不一致"
                )
            return {
                "topic": topic,
                "created": False,
                "partitions": current_partitions,
                "replication_factor": replication_factor,
            }
        result = admin.create_topics(
            [
                NewTopic(
                    name=topic,
                    num_partitions=partitions,
                    replication_factor=replication_factor,
                )
            ],
            timeout_ms=15000,
        )
        # kafka-python 的 create_topics 返回 topic -> future 的映射。
        if isinstance(result, Mapping):
            for future in result.values():
                if hasattr(future, "result"):
                    future.result(timeout=15)
        # 等待 controller 将新 topic 元数据传播到可用的 leader。
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            descriptions = admin.describe_topics([topic])
            description = descriptions[0] if isinstance(descriptions, list) else descriptions
            topic_partitions = description.get("partitions") or []
            if len(topic_partitions) == partitions and all(
                item.get("leader") is not None for item in topic_partitions
            ):
                return {
                    "topic": topic,
                    "created": True,
                    "partitions": len(topic_partitions),
                    "replication_factor": replication_factor,
                }
            time.sleep(0.2)
        raise TimeoutError(f"Kafka topic {topic} 元数据未在 15s 内就绪")
    finally:
        admin.close()


class KafkaEventPublisher:
    """按关系键向真实 Kafka topic 写入事件 JSON；允许发布非法事件用于故障注入。"""

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        client_id: str = "module7-event-publisher",
    ) -> None:
        kafka = _import_kafka()
        self.topic = topic
        self.bootstrap_servers = bootstrap_servers
        self._producer = kafka.KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            client_id=client_id,
            acks="all",
            retries=3,
            request_timeout_ms=20000,
            max_block_ms=20000,
            key_serializer=lambda value: value,
            value_serializer=lambda value: json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8"),
        )

    def publish(
        self,
        raw_event: Mapping[str, Any],
        inject_seq: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(raw_event, Mapping):
            raise TypeError("事件必须是 JSON 对象")
        key = partition_key_bytes(raw_event)
        payload = dict(raw_event)
        if inject_seq is not None:
            # 仅作为传输层注入顺序元数据，协议校验会忽略非协议字段。
            payload["_inject_seq"] = int(inject_seq)
        future = self._producer.send(
            self.topic,
            key=key,
            value=payload,
        )
        metadata = future.get(timeout=15)
        return {
            "topic": metadata.topic,
            "partition": metadata.partition,
            "offset": metadata.offset,
            "key": key.decode("utf-8"),
        }

    def publish_many(self, events) -> list[dict[str, Any]]:
        return [self.publish(event) for event in events]

    def flush(self) -> None:
        self._producer.flush()

    def close(self) -> None:
        self._producer.close()


class KafkaBatchReader:
    """无自动提交地从真实 Kafka 读取事件，支持从指定分区位点重放。"""

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str = "module7-replay",
        auto_offset_reset: str = "earliest",
    ) -> None:
        kafka = _import_kafka()
        self.topic = topic
        self.bootstrap_servers = bootstrap_servers
        self._consumer = kafka.KafkaConsumer(
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=False,
            request_timeout_ms=20000,
            value_deserializer=lambda value: json.loads(value.decode("utf-8")),
            key_deserializer=lambda value: value.decode("utf-8") if value else None,
        )

    def _to_record(self, record) -> dict[str, Any]:
        return {
            "topic": record.topic,
            "partition": int(record.partition),
            "offset": int(record.offset),
            "key": record.key,
            "value": record.value,
        }

    def read_from(
        self,
        offsets: Mapping[int, int],
        expected_records: int | None = None,
        timeout_ms: int = 15000,
        idle_timeout_ms: int = 1200,
    ) -> list[dict[str, Any]]:
        """显式 seek 到给定分区位点并读取记录。

        当指定 ``expected_records`` 时，读到指定条数即停止；否则在首次读到记录后
        连续空闲超过 ``idle_timeout_ms`` 时停止。返回结果按 (partition, offset) 排序，
        与 Kafka 分区日志顺序一致。
        """
        from kafka import TopicPartition  # type: ignore

        assigned = [
            TopicPartition(self.topic, int(partition))
            for partition in sorted(offsets)
        ]
        if assigned:
            self._consumer.assign(assigned)
            for topic_partition in assigned:
                self._consumer.seek(
                    topic_partition,
                    int(offsets[topic_partition.partition]),
                )
        deadline = time.monotonic() + timeout_ms / 1000.0
        last_new = time.monotonic()
        output: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            if expected_records is not None and len(output) >= expected_records:
                break
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            polled = self._consumer.poll(
                timeout_ms=min(500, remaining_ms),
                max_records=1000,
            )
            new_count = 0
            for _, records in polled.items():
                for record in records:
                    output.append(self._to_record(record))
                    new_count += 1
            if new_count:
                last_new = time.monotonic()
            elif output and (time.monotonic() - last_new) * 1000 >= idle_timeout_ms:
                break
        output.sort(key=lambda item: (item["partition"], item["offset"]))
        return output

    def replay_from(
        self,
        offsets: Mapping[int, int],
        expected_records: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.read_from(offsets, expected_records=expected_records)

    def end_offsets(self, partitions: int) -> dict[int, int]:
        """返回各分区当前末尾位点（下一条记录的 offset）。"""
        from kafka import TopicPartition  # type: ignore

        topic_partitions = [TopicPartition(self.topic, p) for p in range(partitions)]
        ends = self._consumer.end_offsets(topic_partitions)
        return {int(tp.partition): int(offset) for tp, offset in ends.items()}

    def close(self) -> None:
        self._consumer.close()


def validate_kafka_event(raw_event: Mapping[str, Any]) -> bool:
    """适配器自检辅助：协议校验通过且分区键使用关系键。"""
    result = validate_event(raw_event)
    return bool(
        result.valid
        and isinstance(raw_event.get("dataset"), str)
        and isinstance(raw_event.get("src"), int)
        and isinstance(raw_event.get("dst"), int)
        and partition_key_bytes(raw_event).decode("utf-8")
        == relation_key(raw_event)
    )
