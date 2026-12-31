# -*- coding: utf-8 -*-
"""真实 Kafka 接入适配器（懒加载 kafka-python，不阻塞无 Kafka 环境）。

当前机器没有 Kafka broker 和 spark-sql-kafka 连接器，因此本地实验使用
LocalFileTopic + Spark JSON file source 代替；本文件保留标准 Kafka 生产/读取
入口，安装 ``kafka-python`` 并提供 broker 后即可切换。
"""
from __future__ import annotations

import json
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
            "未安装 kafka-python；本地离线实验请使用 LocalFileTopic，"
            "或在安装 kafka-python 并配置 broker 后使用 Kafka 适配器。"
        ) from exc
    return kafka


class KafkaEventPublisher:
    """按关系键向 Kafka topic 写入事件 JSON；发布前不强制校验，以便注入非法事件。"""

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        client_id: str = "module7-event-publisher",
    ) -> None:
        kafka = _import_kafka()
        self.topic = topic
        self._producer = kafka.KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            client_id=client_id,
            acks="all",
            key_serializer=lambda value: value,
            value_serializer=lambda value: json.dumps(
                value, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
        )

    def publish(self, raw_event: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(raw_event, Mapping):
            raise TypeError("事件必须是 JSON 对象")
        future = self._producer.send(
            self.topic,
            key=partition_key_bytes(raw_event),
            value=dict(raw_event),
        )
        metadata = future.get(timeout=10)
        return {
            "topic": metadata.topic,
            "partition": metadata.partition,
            "offset": metadata.offset,
            "key": partition_key_bytes(raw_event).decode("utf-8"),
        }

    def publish_many(self, events) -> list[dict[str, Any]]:
        return [self.publish(event) for event in events]

    def close(self) -> None:
        self._producer.close()


class KafkaBatchReader:
    """无自动提交地从 Kafka 读取一批事件，用于位点重放和批处理对账。"""

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str = "module7-replay",
        auto_offset_reset: str = "earliest",
    ) -> None:
        kafka = _import_kafka()
        self.topic = topic
        self._consumer = kafka.KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=False,
            value_deserializer=lambda value: json.loads(value.decode("utf-8")),
        )

    def read_batch(self, max_records: int = 1000, timeout_ms: int = 1000) -> list[dict[str, Any]]:
        if max_records < 1:
            raise ValueError("max_records 必须为正整数")
        polled = self._consumer.poll(timeout_ms=timeout_ms, max_records=max_records)
        output: list[dict[str, Any]] = []
        for topic_partition, records in polled.items():
            for record in records:
                output.append(
                    {
                        "topic": record.topic,
                        "partition": record.partition,
                        "offset": record.offset,
                        "key": record.key.decode("utf-8") if isinstance(record.key, bytes) else record.key,
                        "value": record.value,
                    }
                )
        output.sort(key=lambda item: (item["partition"], item["offset"]))
        return output

    def replay_from(
        self,
        offsets: Mapping[int, int],
        max_records: int = 1000,
    ) -> list[dict[str, Any]]:
        """显式 seek 到给定分区位点，读取最多 max_records 条记录。"""
        from kafka import TopicPartition  # type: ignore

        partitions = [
            TopicPartition(self.topic, int(partition), int(offset))
            for partition, offset in sorted(offsets.items())
        ]
        if partitions:
            self._consumer.assign(partitions)
        return self.read_batch(max_records=max_records)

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
