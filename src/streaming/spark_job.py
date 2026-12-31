# -*- coding: utf-8 -*-
"""Spark Structured Streaming 流处理作业。

本地无 Kafka 时使用 Spark JSON file source；有 Kafka 环境时可切换到
``source="kafka"``（需安装 spark-sql-kafka 连接器）。每个微批在
``foreachBatch`` 中调用模块 7 的状态机，并把完整状态原子写入独立的状态
Checkpoint；Spark 自己的 offset/WAL Checkpoint 由 Spark 管理。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Spark 的 Json file source 在缺少字段时会写入 null；这些字段仍会被状态机判为非法。
SPARK_EVENT_FIELDS = (
    "event_id",
    "dataset",
    "operation",
    "src",
    "dst",
    "version",
    "event_time",
    "is_synthetic",
)
SPARK_KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1"
SPARK_KAFKA_REPOSITORY = "https://repo1.maven.org/maven2"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def spark_event_schema():
    from pyspark.sql.types import BooleanType, LongType, StringType, StructField, StructType

    return StructType(
        [
            StructField("event_id", StringType(), True),
            StructField("dataset", StringType(), True),
            StructField("operation", StringType(), True),
            StructField("src", LongType(), True),
            StructField("dst", LongType(), True),
            StructField("version", LongType(), True),
            StructField("event_time", StringType(), True),
            StructField("is_synthetic", BooleanType(), True),
            StructField("_inject_seq", LongType(), True),
        ]
    )


def write_json_atomic(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        indent=2,
    )
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _create_baseline_state(config_path: str, repo_root: str):
    from src.streaming.baseline import load_baseline
    from src.streaming.state import IncrementalGraphState

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    baseline = load_baseline(
        tag=config.get("tag", "livejournal_e1"),
        max_src=config.get("max_src"),
        community_algorithm=config.get("community_algorithm", "lpa"),
        root=repo_root,
    )
    community = baseline.community_by_node if baseline.community_available else None
    return IncrementalGraphState.from_baseline(
        baseline.tag,
        baseline.edges,
        community_by_node=community,
    )


def _process_batch(
    batch_df,
    epoch_id: int,
    *,
    repo_root: str,
    state_checkpoint_dir: str,
    baseline_config_path: str,
    batch_log_path: str,
) -> None:
    """foreachBatch 函数：按注入顺序应用事件并保存完整状态快照。"""
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.streaming.checkpoint import CheckpointManager

    rows = [row.asDict(recursive=True) for row in batch_df.collect()]
    rows.sort(
        key=lambda row: (
            row.get("_inject_seq") is None,
            int(row.get("_inject_seq") or 0),
        )
    )
    manager = CheckpointManager(state_checkpoint_dir)
    if manager.exists():
        state = manager.load()
        mode = "resumed_from_checkpoint"
    else:
        state = _create_baseline_state(baseline_config_path, repo_root)
        mode = "initialized_from_baseline"

    outcomes = []
    skipped_processed_offsets = []
    applied_events = 0
    for row in rows:
        seq = row.pop("_inject_seq", None)
        kafka_partition = row.pop("_kafka_partition", None)
        kafka_offset = row.pop("_kafka_offset", None)
        row.pop("_kafka_timestamp", None)
        has_kafka_position = (
            isinstance(kafka_partition, int)
            and not isinstance(kafka_partition, bool)
            and isinstance(kafka_offset, int)
            and not isinstance(kafka_offset, bool)
        )
        if has_kafka_position and state.is_kafka_offset_processed(
            kafka_partition, kafka_offset
        ):
            # 状态快照已保存但 Spark 尚未提交 offset 时崩溃，重启后同一批
            # Kafka 记录会重放；已入账的 (partition, offset) 必须整体跳过，
            # 不能进入 apply_event，否则 total_events/duplicate_events 会翻倍。
            skipped_processed_offsets.append([kafka_partition, kafka_offset])
            continue
        applied_events += 1
        result = state.apply_event(row)
        if has_kafka_position:
            state.mark_kafka_offset_processed(kafka_partition, kafka_offset)
        outcome_record = {
            "inject_seq": seq,
            "event_id": result.get("event_id"),
            "status": result.get("status"),
        }
        if has_kafka_position:
            outcome_record["kafka_partition"] = kafka_partition
            outcome_record["kafka_offset"] = kafka_offset
        outcomes.append(outcome_record)

    manifest = manager.save(
        state,
        batch_id=int(epoch_id),
        metadata={
            "source": "spark_structured_streaming",
            "rows_in_batch": len(rows),
            "applied_events": applied_events,
            "skipped_already_processed_offsets": len(skipped_processed_offsets),
            "processed_kafka_offsets_total": state.processed_kafka_offset_count(),
            "mode": mode,
        },
    )
    log_record = {
        "epoch_id": int(epoch_id),
        "mode": mode,
        "rows": len(rows),
        "applied_events": applied_events,
        "skipped_already_processed_offsets": len(skipped_processed_offsets),
        "skipped_positions": skipped_processed_offsets,
        "processed_kafka_offsets_total": state.processed_kafka_offset_count(),
        "outcomes": outcomes,
        "metrics": state.metrics(),
        "manifest_batch_id": manifest["batch_id"],
    }
    log_path = Path(batch_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(log_record, ensure_ascii=False, sort_keys=True, allow_nan=False)
            + "\n"
        )


def run_spark_phase(
    *,
    repo_root: Path | str,
    input_dir: Path | str,
    checkpoint_dir: Path | str,
    state_checkpoint_dir: Path | str,
    baseline_config_path: Path | str,
    batch_log_path: Path | str,
    source: str = "file",
    kafka_config: dict[str, Any] | None = None,
    query_name: str = "module7_incremental",
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """运行一个 availableNow 步骤；返回时查询已停止，可写新文件后用同 Checkpoint 重启。"""
    repo_root = str(Path(repo_root).resolve())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_checkpoint_dir = Path(state_checkpoint_dir)
    baseline_config_path = Path(baseline_config_path)

    from src.spark_session import get_spark

    extra_conf = None
    if source == "kafka":
        if not kafka_config:
            raise ValueError("source=kafka 时必须提供 kafka_config")
        ivy_dir = Path(repo_root) / ".env" / "spark_kafka_ivy"
        ivy_dir.mkdir(parents=True, exist_ok=True)
        extra_conf = {
            "spark.jars.packages": SPARK_KAFKA_PACKAGE,
            "spark.jars.repositories": SPARK_KAFKA_REPOSITORY,
            "spark.jars.ivy": str(ivy_dir),
        }

    spark = get_spark(
        app_name=f"module7_{query_name}",
        master="local[2]",
        driver_memory="1g",
        shuffle_partitions=2,
        with_graphframes=False,
        extra_conf=extra_conf,
    )
    # PySpark foreachBatch 在 Python worker 进程中执行，显式传递仓库根路径。
    if hasattr(spark, "sparkContext"):
        spark.sparkContext.setLogLevel("ERROR")

    try:
        if source == "kafka":
            # Kafka source 自带固定 schema，不能对 reader 预先 set schema。
            reader = (
                spark.readStream.format("kafka")
                .option("kafka.bootstrap.servers", kafka_config["bootstrap_servers"])
                .option("subscribe", kafka_config["topic"])
                .option(
                    "startingOffsets",
                    kafka_config.get("starting_offsets", "earliest"),
                )
                .option("failOnDataLoss", "false")
            )
            raw = reader.load()
            from pyspark.sql import functions as F

            df = raw.select(
                F.from_json(F.col("value").cast("string"), spark_event_schema()).alias(
                    "event"
                ),
                F.col("partition").cast("long").alias("_kafka_partition"),
                F.col("offset").cast("long").alias("_kafka_offset"),
                F.col("timestamp").alias("_kafka_timestamp"),
            ).select(
                "event.*",
                "_kafka_partition",
                "_kafka_offset",
            )
        else:
            df = (
                spark.readStream.schema(spark_event_schema())
                .option("maxFilesPerTrigger", 1)
                .json(str(input_dir))
            )

        def _batch(batch_df, epoch_id):
            _process_batch(
                batch_df,
                int(epoch_id),
                repo_root=repo_root,
                state_checkpoint_dir=str(state_checkpoint_dir),
                baseline_config_path=str(baseline_config_path),
                batch_log_path=str(batch_log_path),
            )

        query = (
            df.writeStream.foreachBatch(_batch)
            .option("checkpointLocation", str(checkpoint_dir))
            .trigger(availableNow=True)
            .queryName(query_name)
            .start()
        )
        query.awaitTermination(timeout=timeout_seconds)
        if query.isActive:
            query.stop()
            raise TimeoutError(f"Spark Structured Streaming 查询超过 {timeout_seconds}s")
        return {
            "query_id": query.id,
            "run_id": query.runId,
            "source": source,
            "input_dir": str(input_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "state_checkpoint_dir": str(state_checkpoint_dir),
        }
    finally:
        spark.stop()
