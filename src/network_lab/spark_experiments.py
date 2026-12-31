# -*- coding: utf-8 -*-
"""模块 6：Spark 优化实验室的受控实验运行器与 Event Log 解析。

实验目标不是只展示一条耗时曲线，而是固定业务输入与输出哈希，一次只改变
一个主要 Spark 因素，保留每档预热和至少 3 次正式运行，并从 Spark Event Log
提取 Shuffle、Spill、GC、阶段耗时、任务分位数与 Join/Exchange 证据。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab import framework  # noqa: E402


MODULE = "spark_lab"
TAG = "facebook"
DATASET = "facebook"
RESULTS_DIR = framework.RESULTS_ROOT / MODULE
EVENT_LOG_ROOT = framework.PROJECT_ROOT / ".env" / "spark_lab_event_logs"
RUNNER_STATE_ROOT = framework.PROJECT_ROOT / ".env" / "spark_lab_runner_state"
DEFAULT_REPEATS = 3
DEFAULT_WARMUP = 1
DEFAULT_TIMEOUT_SECONDS = 240
SYNTHETIC_ROWS = 120_000
SYNTHETIC_KEYS = 64
GRAPH_WORKLOAD = "facebook_relation_degree_join"
SYNTHETIC_WORKLOAD = "same_total_key_skew_aggregation"

GROUP_DESCRIPTIONS = {
    "shuffle_partitions": "改变 shuffle.partitions，比较分区数过少或过多时的 Shuffle、任务开销与耗时",
    "aqe": "比较 Adaptive Query Execution 开启与关闭对执行计划和耗时的影响",
    "join_strategy": "在相同关系作业上比较显式 Broadcast Join 与 Sort Merge Join",
    "cache": "enriched 关系被两个动作重复使用时，比较缓存与不缓存",
    "checkpoint": "比较 eager checkpoint 物化后复用与直接沿血缘重算",
    "skew": "固定行数、键数和最终聚合总值，比较均匀键分布与合成倾斜键分布",
    "parallelism": "比较 local[1]、local[4] 与真实两 Worker 的 local-cluster[2,1,1024]",
}

GROUP_FACTORS = {
    "shuffle_partitions": "shuffle.partitions",
    "aqe": "spark.sql.adaptive.enabled",
    "join_strategy": "join_strategy",
    "cache": "cache_enabled",
    "checkpoint": "checkpoint_enabled",
    "skew": "synthetic_key_distribution",
    "parallelism": "spark.master",
}

REQUIRED_GROUPS = tuple(GROUP_DESCRIPTIONS)


@dataclass(frozen=True)
class ExperimentConfig:
    group: str
    config_id: str
    label: str
    is_baseline: bool
    level: str
    workload: str
    master: str = "local[4]"
    driver_memory: str = "2g"
    shuffle_partitions: int = 32
    aqe: bool = True
    join_strategy: str = "auto"
    cache_enabled: bool = False
    checkpoint_enabled: bool = False
    distribution: str = "not_applicable"

    @property
    def factor(self) -> str:
        return GROUP_FACTORS[self.group]

    def settings(self) -> dict[str, Any]:
        return {
            "master": self.master,
            "driver_memory": self.driver_memory,
            "shuffle_partitions": self.shuffle_partitions,
            "aqe": self.aqe,
            "join_strategy": self.join_strategy,
            "cache_enabled": self.cache_enabled,
            "checkpoint_enabled": self.checkpoint_enabled,
            "distribution": self.distribution,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "factor": self.factor}


def experiment_matrix() -> tuple[ExperimentConfig, ...]:
    """Seven independent factor groups and sixteen controlled configurations."""
    configs: list[ExperimentConfig] = []

    for config_id, level, label, baseline, partitions in (
        ("shuffle_8", "8", "8 个 Shuffle 分区（基线）", True, 8),
        ("shuffle_64", "64", "64 个 Shuffle 分区", False, 64),
        ("shuffle_400", "400", "400 个 Shuffle 分区", False, 400),
    ):
        configs.append(
            ExperimentConfig(
                "shuffle_partitions",
                config_id,
                label,
                baseline,
                level,
                GRAPH_WORKLOAD,
                shuffle_partitions=partitions,
            )
        )

    configs.extend(
        [
            ExperimentConfig(
                "aqe", "aqe_on", "AQE 开启（基线）", True, "on", GRAPH_WORKLOAD
            ),
            ExperimentConfig(
                "aqe", "aqe_off", "AQE 关闭", False, "off", GRAPH_WORKLOAD, aqe=False
            ),
        ]
    )
    configs.extend(
        [
            ExperimentConfig(
                "join_strategy",
                "join_broadcast",
                "Broadcast Join（基线）",
                True,
                "broadcast",
                GRAPH_WORKLOAD,
                join_strategy="broadcast",
            ),
            ExperimentConfig(
                "join_strategy",
                "join_sort_merge",
                "Sort Merge Join",
                False,
                "sort_merge",
                GRAPH_WORKLOAD,
                join_strategy="sort_merge",
            ),
        ]
    )
    configs.extend(
        [
            ExperimentConfig(
                "cache", "cache_off", "不缓存（基线）", True, "off", GRAPH_WORKLOAD
            ),
            ExperimentConfig(
                "cache",
                "cache_on",
                "缓存 enriched",
                False,
                "on",
                GRAPH_WORKLOAD,
                cache_enabled=True,
            ),
        ]
    )
    configs.extend(
        [
            ExperimentConfig(
                "checkpoint",
                "checkpoint_off",
                "不 checkpoint（基线）",
                True,
                "off",
                GRAPH_WORKLOAD,
            ),
            ExperimentConfig(
                "checkpoint",
                "checkpoint_on",
                "eager checkpoint",
                False,
                "on",
                GRAPH_WORKLOAD,
                checkpoint_enabled=True,
            ),
        ]
    )
    configs.extend(
        [
            ExperimentConfig(
                "skew",
                "skew_balanced",
                "均匀键分布（基线）",
                True,
                "balanced",
                SYNTHETIC_WORKLOAD,
                distribution="balanced",
            ),
            ExperimentConfig(
                "skew",
                "skew_hot_key",
                "90% 热点键倾斜",
                False,
                "hot_key",
                SYNTHETIC_WORKLOAD,
                distribution="hot_key",
            ),
        ]
    )
    configs.extend(
        [
            ExperimentConfig(
                "parallelism",
                "parallel_local1",
                "local[1]（基线）",
                True,
                "local[1]",
                GRAPH_WORKLOAD,
                master="local[1]",
            ),
            ExperimentConfig(
                "parallelism",
                "parallel_local4",
                "local[4]",
                False,
                "local[4]",
                GRAPH_WORKLOAD,
                master="local[4]",
            ),
            ExperimentConfig(
                "parallelism",
                "parallel_2workers",
                "local-cluster 两 Worker",
                False,
                "local-cluster[2,1,1024]",
                GRAPH_WORKLOAD,
                master="local-cluster[2,1,1024]",
                driver_memory="2g",
            ),
        ]
    )
    return tuple(configs)


def config_by_id(config_id: str) -> ExperimentConfig:
    for config in experiment_matrix():
        if config.config_id == config_id:
            return config
    raise KeyError(f"未知 Spark 实验配置：{config_id}")


def deterministic_signature(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_input_signature(graph: framework.GraphInput) -> str:
    pairs = graph.edges[["src", "dst"]].to_numpy(dtype="<i8", copy=False)
    digest = hashlib.sha256()
    digest.update(b"facebook_undirected_projection_v1\0")
    digest.update(str(len(graph.nodes)).encode("ascii") + b"\0")
    digest.update(np.ascontiguousarray(pairs).tobytes())
    return digest.hexdigest()


def synthetic_input_signature(config: ExperimentConfig) -> str:
    return deterministic_signature(
        {
            "rows": SYNTHETIC_ROWS,
            "keys": SYNTHETIC_KEYS,
            "distribution": config.distribution,
            "value": 1,
        }
    )


def expected_input_signature(config: ExperimentConfig, graph_signature: str) -> str:
    return (
        synthetic_input_signature(config)
        if config.workload == SYNTHETIC_WORKLOAD
        else graph_signature
    )


def _clear_job_group(spark) -> None:
    sc = spark.sparkContext
    sc.setLocalProperty("spark.jobGroup.id", None)
    sc.setLocalProperty("spark.job.description", None)
    sc.setLocalProperty("spark.job.interruptOnCancel", None)


def _execute_graph_workload(spark, config: ExperimentConfig) -> dict[str, Any]:
    from pyspark.sql import functions as F
    from src.common import load_edges

    edges = load_edges(spark, TAG, undirected=True)
    src_degree = edges.groupBy("src").count().withColumnRenamed("count", "src_degree")
    dst_degree = edges.groupBy("dst").count().withColumnRenamed("count", "dst_degree")
    if config.join_strategy == "broadcast":
        src_degree = F.broadcast(src_degree)
        dst_degree = F.broadcast(dst_degree)

    enriched = (
        edges.join(src_degree, on="src", how="inner")
        .join(dst_degree, on="dst", how="inner")
    )
    if config.checkpoint_enabled:
        enriched = enriched.checkpoint(eager=True)
    if config.cache_enabled:
        enriched = enriched.cache()

    try:
        base = enriched.agg(
            F.count("*").alias("matched_edges"),
            F.sum(
                (F.col("src_degree") + F.col("dst_degree")).cast("decimal(38,0)")
            ).alias("weighted_degree_sum"),
            F.sum(
                (F.col("src_degree") * F.col("dst_degree")).cast("decimal(38,0)")
            ).alias("degree_product_sum"),
        ).collect()[0]
        buckets = (
            enriched.withColumn("bucket", F.pmod(F.col("src_degree"), F.lit(8)))
            .groupBy("bucket")
            .agg(
                F.count("*").alias("edge_count"),
                F.sum("dst_degree").cast("decimal(38,0)").alias("dst_degree_sum"),
            )
            .orderBy("bucket")
            .collect()
        )
    finally:
        if config.cache_enabled:
            enriched.unpersist()

    payload = {
        "workload": GRAPH_WORKLOAD,
        "matched_edges": int(base["matched_edges"]),
        "weighted_degree_sum": str(int(base["weighted_degree_sum"])),
        "degree_product_sum": str(int(base["degree_product_sum"])),
        "buckets": [
            [
                int(row["bucket"]),
                int(row["edge_count"]),
                str(int(row["dst_degree_sum"])),
            ]
            for row in buckets
        ],
    }
    return {
        "output_signature": deterministic_signature(payload),
        "output_summary": payload,
        "matched_edges": payload["matched_edges"],
        "weighted_degree_sum": payload["weighted_degree_sum"],
        "degree_product_sum": payload["degree_product_sum"],
    }


def _execute_synthetic_workload(spark, config: ExperimentConfig) -> dict[str, Any]:
    from pyspark.sql import functions as F

    rows = spark.range(0, SYNTHETIC_ROWS, 1, 4)
    if config.distribution == "balanced":
        keyed = rows.withColumn("key", F.pmod(F.col("id"), F.lit(SYNTHETIC_KEYS)))
    elif config.distribution == "hot_key":
        keyed = rows.withColumn(
            "key",
            F.when(F.pmod(F.col("id"), F.lit(10)) != 0, F.lit(0)).otherwise(
                F.pmod(F.floor(F.col("id") / F.lit(10)), F.lit(SYNTHETIC_KEYS))
            ),
        )
    else:
        raise ValueError(f"不支持的合成键分布：{config.distribution}")
    keyed = keyed.withColumn("value", F.lit(1))
    per_key = keyed.groupBy("key").agg(
        F.count("*").alias("row_count"),
        F.sum("value").alias("value_sum"),
    )
    total = per_key.agg(
        F.sum("row_count").alias("total_rows"),
        F.sum("value_sum").alias("total_value"),
        F.count("*").alias("observed_keys"),
    ).collect()[0]
    payload = {
        "workload": SYNTHETIC_WORKLOAD,
        "total_rows": int(total["total_rows"]),
        "total_value": int(total["total_value"]),
        "observed_keys": int(total["observed_keys"]),
        "input_rows": SYNTHETIC_ROWS,
        "configured_keys": SYNTHETIC_KEYS,
        "distribution": config.distribution,
    }
    signature_payload = {
        "workload": SYNTHETIC_WORKLOAD,
        "total_rows": payload["total_rows"],
        "total_value": payload["total_value"],
        "observed_keys": payload["observed_keys"],
    }
    return {
        "output_signature": deterministic_signature(signature_payload),
        "output_summary": payload,
        "matched_edges": None,
        "weighted_degree_sum": None,
        "degree_product_sum": None,
    }


def execute_once(
    spark,
    config: ExperimentConfig,
    *,
    phase: str,
    repeat: int,
    job_group_id: str,
) -> dict[str, Any]:
    sc = spark.sparkContext
    sc.setJobGroup(job_group_id, f"spark_lab {config.config_id} {phase} {repeat}", False)
    started = time.perf_counter()
    try:
        output = (
            _execute_synthetic_workload(spark, config)
            if config.workload == SYNTHETIC_WORKLOAD
            else _execute_graph_workload(spark, config)
        )
        return {
            "phase": phase,
            "repeat": int(repeat),
            "job_group_id": job_group_id,
            "status": "success",
            "timeout": False,
            "runtime_seconds": time.perf_counter() - started,
            "error": "",
            **output,
        }
    except Exception as exc:  # 单次失败必须进入结果，而不能静默删除
        return {
            "phase": phase,
            "repeat": int(repeat),
            "job_group_id": job_group_id,
            "status": "failed",
            "timeout": False,
            "runtime_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
            "output_signature": "",
            "output_summary": {},
            "matched_edges": None,
            "weighted_degree_sum": None,
            "degree_product_sum": None,
        }
    finally:
        _clear_job_group(spark)


def worker_extra_conf(config: ExperimentConfig, event_log_dir: Path) -> dict[str, str]:
    event_log_dir.mkdir(parents=True, exist_ok=True)
    return {
        "spark.eventLog.enabled": "true",
        "spark.eventLog.dir": event_log_dir.resolve().as_uri(),
        "spark.eventLog.compress": "false",
        "spark.eventLog.logStageExecutorMetrics": "true",
        "spark.sql.adaptive.enabled": "true" if config.aqe else "false",
        "spark.sql.shuffle.partitions": str(config.shuffle_partitions),
        "spark.sql.autoBroadcastJoinThreshold": (
            "-1" if config.join_strategy == "sort_merge" else "10485760"
        ),
    }


def _spark_environment(spark, config: ExperimentConfig) -> dict[str, Any]:
    jvm = spark.sparkContext._jvm
    return {
        "spark_version": str(spark.version),
        "java_version": str(jvm.java.lang.System.getProperty("java.version")),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpu_count": int(os.cpu_count() or 0),
        "config_master": config.master,
        "applied_master": str(spark.sparkContext.master),
        "driver_memory": config.driver_memory,
        "executor_memory": (
            "1024m" if config.master.startswith("local-cluster") else "同 driver 进程"
        ),
    }


def run_worker(
    config_id: str,
    *,
    state_file: Path,
    event_log_dir: Path,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
) -> int:
    """在独立 Spark 应用中运行一个配置，保证静态参数与 Event Log 隔离。"""
    config = config_by_id(config_id)
    records: list[dict[str, Any]] = []
    environment: dict[str, Any] = {}
    event_files: list[str] = []
    spark = None
    try:
        if event_log_dir.exists():
            shutil.rmtree(event_log_dir)
        event_log_dir.mkdir(parents=True)
        from src.spark_session import get_spark

        spark = get_spark(
            f"spark_lab_{config.config_id}",
            master=config.master,
            driver_memory=config.driver_memory,
            shuffle_partitions=config.shuffle_partitions,
            with_graphframes=False,
            extra_conf=worker_extra_conf(config, event_log_dir),
        )
        environment = _spark_environment(spark, config)
        for warm_index in range(1, warmup + 1):
            group_id = f"spark_lab:{config.config_id}:warmup:{warm_index}"
            records.append(
                execute_once(
                    spark,
                    config,
                    phase="warmup",
                    repeat=warm_index,
                    job_group_id=group_id,
                )
            )
        for repeat in range(1, repeats + 1):
            group_id = f"spark_lab:{config.config_id}:formal:{repeat}"
            records.append(
                execute_once(
                    spark,
                    config,
                    phase="formal",
                    repeat=repeat,
                    job_group_id=group_id,
                )
            )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if not records:
            for repeat in range(1, warmup + 1):
                records.append(
                    {
                        "phase": "warmup",
                        "repeat": repeat,
                        "job_group_id": f"spark_lab:{config.config_id}:warmup:{repeat}",
                        "status": "failed",
                        "timeout": False,
                        "runtime_seconds": None,
                        "error": error,
                        "output_signature": "",
                        "output_summary": {},
                        "matched_edges": None,
                        "weighted_degree_sum": None,
                        "degree_product_sum": None,
                    }
                )
            for repeat in range(1, repeats + 1):
                records.append(
                    {
                        "phase": "formal",
                        "repeat": repeat,
                        "job_group_id": f"spark_lab:{config.config_id}:formal:{repeat}",
                        "status": "failed",
                        "timeout": False,
                        "runtime_seconds": None,
                        "error": error,
                        "output_signature": "",
                        "output_summary": {},
                        "matched_edges": None,
                        "weighted_degree_sum": None,
                        "degree_product_sum": None,
                    }
                )
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                pass
        if event_log_dir.is_dir():
            event_files = [
                str(path.resolve())
                for path in sorted(event_log_dir.iterdir())
                if path.is_file() and not path.name.endswith(".crc")
            ]
    framework.write_json_file(
        state_file,
        {
            "config": config.to_dict(),
            "environment": environment,
            "event_files": event_files,
            "records": records,
        },
    )
    return 0 if all(item["status"] == "success" for item in records) else 1


def _task_metric_sum(tasks: list[dict[str, Any]]) -> dict[str, float | int]:
    result: dict[str, float | int] = defaultdict(float)
    for task in tasks:
        metrics = task["metrics"]
        result["memory_spill_bytes"] += metrics.get("Memory Bytes Spilled") or 0
        result["disk_spill_bytes"] += metrics.get("Disk Bytes Spilled") or 0
        result["gc_time_ms"] += metrics.get("JVM GC Time") or 0
        result["executor_run_time_ms"] += metrics.get("Executor Run Time") or 0
        result["executor_cpu_time_ms"] += metrics.get("Executor CPU Time") or 0
        shuffle_read = metrics.get("Shuffle Read Metrics") or {}
        shuffle_write = metrics.get("Shuffle Write Metrics") or {}
        read_bytes = (shuffle_read.get("Remote Bytes Read") or 0) + (
            shuffle_read.get("Local Bytes Read") or 0
        )
        result["shuffle_read_bytes"] += read_bytes
        result["shuffle_read_records"] += shuffle_read.get("Total Records Read") or 0
        result["shuffle_write_bytes"] += shuffle_write.get("Shuffle Bytes Written") or 0
        result["shuffle_write_records"] += (
            shuffle_write.get("Shuffle Records Written") or 0
        )
    for key, value in list(result.items()):
        result[key] = int(value)
    return result


def _sanitize_stage_name(name: str) -> str:
    """移除调用点中的机器绝对路径，只保留脚本文件名和行号。"""
    def basename(match: re.Match) -> str:
        return re.split(r"[\\/]", match.group(0))[-1]

    return re.sub(r"(?:[A-Za-z]:[\\/]|/)[^\s)]+", basename, str(name))


def parse_event_log(path: str | Path) -> dict[str, Any]:
    """解析 Spark 3.5 JSON-lines Event Log，并按 job group 聚合证据。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 Spark Event Log：{path}")
    spark_version = None
    app_id = None
    app_start = None
    app_end = None
    jobs: dict[int, dict[str, Any]] = {}
    stages: dict[tuple[int, int], dict[str, Any]] = {}
    task_metrics: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    task_attempts: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    sql_plans: dict[str, str] = {}

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("Event")
            if kind == "SparkListenerLogStart":
                spark_version = event.get("Spark Version")
            elif kind == "SparkListenerApplicationStart":
                app_id = event.get("App ID")
                app_start = event.get("Timestamp")
            elif kind == "SparkListenerApplicationEnd":
                app_end = event.get("Timestamp")
            elif kind == "SparkListenerJobStart":
                props = event.get("Properties") or {}
                group_id = props.get("spark.jobGroup.id") or "__ungrouped__"
                execution_ids = []
                for key in ("spark.sql.execution.id", "spark.sql.execution.root.id"):
                    value = props.get(key)
                    if value is not None:
                        execution_ids.append(str(value))
                jobs[int(event["Job ID"])] = {
                    "group": str(group_id),
                    "submission": event.get("Submission Time"),
                    "stage_ids": [int(item) for item in event.get("Stage IDs") or []],
                    "sql_execution_ids": sorted(set(execution_ids)),
                    "completion": None,
                    "result": None,
                }
            elif kind == "SparkListenerJobEnd":
                job = jobs.get(int(event["Job ID"]))
                if job is not None:
                    job["completion"] = event.get("Completion Time")
                    job["result"] = (event.get("Job Result") or {}).get("Result")
            elif kind == "SparkListenerStageSubmitted":
                info = event.get("Stage Info") or {}
                key = (int(info.get("Stage ID", -1)), int(info.get("Stage Attempt ID", 0)))
                stages[key] = {
                    "name": _sanitize_stage_name(
                        str(info.get("Stage Name") or "未命名阶段")
                    ),
                    "submission": info.get("Submission Time"),
                    "completion": None,
                    "failed": False,
                }
            elif kind == "SparkListenerStageCompleted":
                info = event.get("Stage Info") or {}
                key = (int(info.get("Stage ID", -1)), int(info.get("Stage Attempt ID", 0)))
                entry = stages.setdefault(
                    key,
                    {
                        "name": _sanitize_stage_name(
                            str(info.get("Stage Name") or "未命名阶段")
                        ),
                        "submission": None,
                    },
                )
                entry["name"] = _sanitize_stage_name(
                    str(info.get("Stage Name") or entry["name"])
                )
                entry["submission"] = info.get("Submission Time", entry.get("submission"))
                entry["completion"] = info.get("Completion Time")
                entry["failed"] = bool(info.get("Failure Reason"))
            elif kind == "SparkListenerTaskEnd":
                stage_key = (int(event.get("Stage ID", -1)), int(event.get("Stage Attempt ID", 0)))
                task_info = event.get("Task Info") or {}
                reason = (event.get("Task End Reason") or {}).get("Reason", "Unknown")
                launch = task_info.get("Launch Time")
                finish = task_info.get("Finish Time")
                duration = float(finish - launch) if launch is not None and finish is not None else None
                record = {
                    "task_id": task_info.get("Task ID"),
                    "index": int(task_info.get("Index", task_info.get("Task ID", 0))),
                    "success": reason == "Success",
                    "duration_ms": duration,
                    "metrics": event.get("Task Metrics") or {},
                }
                task_metrics[stage_key].append(record)
                task_attempts[(stage_key[0], stage_key[1], record["index"])].append(record)
            elif kind in (
                "org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionStart",
                "org.apache.spark.sql.execution.ui.SparkListenerSQLAdaptiveExecutionUpdate",
            ):
                execution_id = event.get("executionId")
                plan = event.get("physicalPlanDescription")
                if execution_id is not None and plan:
                    sql_plans[str(execution_id)] = str(plan)

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for job in jobs.values():
        by_group[job["group"]].append(job)

    groups: dict[str, dict[str, Any]] = {}
    for group_id, group_jobs in by_group.items():
        stage_ids = sorted({stage_id for job in group_jobs for stage_id in job["stage_ids"]})
        stage_keys = {
            key for key in stages if key[0] in stage_ids
        }
        successful_tasks: list[dict[str, Any]] = []
        failed_count = 0
        for key in stage_keys:
            for task in task_metrics.get(key, []):
                if task["success"]:
                    successful_tasks.append(task)
                else:
                    failed_count += 1
        retry_count = 0
        for key, attempts in task_attempts.items():
            if (key[0], key[1]) in stage_keys and len(attempts) > 1:
                retry_count += len(attempts) - 1
        metrics = _task_metric_sum(successful_tasks)
        durations = [
            task["duration_ms"]
            for task in successful_tasks
            if task["duration_ms"] is not None
        ]
        stage_durations = []
        for key in stage_keys:
            stage = stages[key]
            submission, completion = stage.get("submission"), stage.get("completion")
            if submission is not None and completion is not None:
                stage_durations.append(
                    {
                        "name": stage["name"],
                        "duration_ms": float(completion - submission),
                    }
                )
        slowest = max(stage_durations, key=lambda item: item["duration_ms"], default=None)
        job_submissions = [j["submission"] for j in group_jobs if j.get("submission") is not None]
        job_completions = [j["completion"] for j in group_jobs if j.get("completion") is not None]
        plans = []
        seen_exec = set()
        for job in group_jobs:
            for execution_id in job["sql_execution_ids"]:
                if execution_id not in seen_exec and execution_id in sql_plans:
                    plans.append(sql_plans[execution_id])
                    seen_exec.add(execution_id)
        plan_text = "\n".join(plans)
        groups[group_id] = {
            "job_count": len(group_jobs),
            "stage_count": len(stage_keys),
            "job_span_ms": (
                float(max(job_completions) - min(job_submissions))
                if job_submissions and job_completions
                else None
            ),
            "stage_work_ms": float(sum(item["duration_ms"] for item in stage_durations)),
            "slowest_stage_name": slowest["name"] if slowest else "",
            "slowest_stage_duration_ms": slowest["duration_ms"] if slowest else None,
            "task_count": len(successful_tasks),
            "failed_task_count": failed_count,
            "retry_task_count": retry_count,
            "task_p50_ms": float(np.percentile(durations, 50)) if durations else None,
            "task_p95_ms": float(np.percentile(durations, 95)) if durations else None,
            "task_max_ms": max(durations) if durations else None,
            "exchange_count": len(re.findall(r"\bExchange\b", plan_text)),
            "broadcast_join_count": len(
                re.findall(r"\b(?:BroadcastHashJoin|BroadcastNestedLoopJoin)\b", plan_text)
            ),
            "sort_merge_join_count": len(re.findall(r"\bSortMergeJoin\b", plan_text)),
            "sql_execution_count": len(seen_exec),
            **metrics,
        }
    return {
        "event_log_file": path.name,
        "event_log_sha256": _sha256_file(path),
        "application_id": app_id,
        "spark_version": spark_version,
        "app_duration_ms": (
            float(app_end - app_start)
            if app_start is not None and app_end is not None
            else None
        ),
        "groups": groups,
    }


EVENT_METRIC_COLUMNS = (
    "application_id",
    "app_duration_ms",
    "job_count",
    "stage_count",
    "job_span_ms",
    "stage_work_ms",
    "shuffle_read_bytes",
    "shuffle_write_bytes",
    "shuffle_read_records",
    "shuffle_write_records",
    "memory_spill_bytes",
    "disk_spill_bytes",
    "gc_time_ms",
    "executor_run_time_ms",
    "executor_cpu_time_ms",
    "task_count",
    "failed_task_count",
    "retry_task_count",
    "task_p50_ms",
    "task_p95_ms",
    "task_max_ms",
    "exchange_count",
    "broadcast_join_count",
    "sort_merge_join_count",
    "slowest_stage_name",
    "slowest_stage_duration_ms",
)

RUN_COLUMNS = (
    "dataset",
    "tag",
    "module",
    "group",
    "factor",
    "config_id",
    "config_label",
    "is_baseline",
    "level",
    "workload",
    "phase",
    "repeat",
    "job_group_id",
    "status",
    "timeout",
    "runtime_seconds",
    "master",
    "driver_memory",
    "declared_parallelism",
    "shuffle_partitions",
    "aqe_enabled",
    "join_strategy",
    "cache_enabled",
    "checkpoint_enabled",
    "data_distribution",
    "input_signature",
    "output_signature",
    "output_summary_json",
    "matched_edges",
    "weighted_degree_sum",
    "degree_product_sum",
    "event_log_file",
    "event_log_sha256",
    *EVENT_METRIC_COLUMNS,
    "error",
)


def _declared_parallelism(master: str) -> int | None:
    match = re.fullmatch(r"local\[(\d+)\]", master)
    if match:
        return int(match.group(1))
    match = re.fullmatch(r"local-cluster\[(\d+),(\d+),(\d+)\]", master)
    if match:
        return int(match.group(1)) * int(match.group(2))
    if master == "local[*]":
        return int(os.cpu_count() or 0)
    return None


def combine_run_and_event(
    config: ExperimentConfig,
    record: Mapping[str, Any],
    event: Mapping[str, Any] | None,
    *,
    input_signature: str,
) -> dict[str, Any]:
    group_id = str(record.get("job_group_id") or "")
    metrics = (event or {}).get("groups", {}).get(group_id, {})
    row: dict[str, Any] = {
        "dataset": DATASET,
        "tag": TAG,
        "module": MODULE,
        "group": config.group,
        "factor": config.factor,
        "config_id": config.config_id,
        "config_label": config.label,
        "is_baseline": config.is_baseline,
        "level": config.level,
        "workload": config.workload,
        "phase": record.get("phase"),
        "repeat": int(record.get("repeat", 0)),
        "job_group_id": group_id,
        "status": record.get("status", "failed"),
        "timeout": bool(record.get("timeout", False)),
        "runtime_seconds": record.get("runtime_seconds"),
        "master": config.master,
        "driver_memory": config.driver_memory,
        "declared_parallelism": _declared_parallelism(config.master),
        "shuffle_partitions": config.shuffle_partitions,
        "aqe_enabled": config.aqe,
        "join_strategy": config.join_strategy,
        "cache_enabled": config.cache_enabled,
        "checkpoint_enabled": config.checkpoint_enabled,
        "data_distribution": config.distribution,
        "input_signature": input_signature,
        "output_signature": record.get("output_signature") or "",
        "output_summary_json": json.dumps(
            record.get("output_summary") or {},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
        "matched_edges": record.get("matched_edges"),
        "weighted_degree_sum": record.get("weighted_degree_sum"),
        "degree_product_sum": record.get("degree_product_sum"),
        "event_log_file": (event or {}).get("event_log_file", ""),
        "event_log_sha256": (event or {}).get("event_log_sha256", ""),
        "application_id": (event or {}).get("application_id"),
        "error": record.get("error") or "",
    }
    for column in EVENT_METRIC_COLUMNS:
        row.setdefault(column, metrics.get(column))
    return row


def _terminate_process_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.kill()


def _failure_records(config: ExperimentConfig, error: str, timeout: bool, repeats: int, warmup: int):
    records = []
    for phase, count in (("warmup", warmup), ("formal", repeats)):
        for repeat in range(1, count + 1):
            records.append(
                {
                    "phase": phase,
                    "repeat": repeat,
                    "job_group_id": f"spark_lab:{config.config_id}:{phase}:{repeat}",
                    "status": "timeout" if timeout else "failed",
                    "timeout": timeout,
                    "runtime_seconds": None,
                    "error": error,
                    "output_signature": "",
                    "output_summary": {},
                    "matched_edges": None,
                    "weighted_degree_sum": None,
                    "degree_product_sum": None,
                }
            )
    return records


def _run_config_in_subprocess(
    config: ExperimentConfig,
    *,
    repeats: int,
    warmup: int,
    timeout_seconds: int,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    EVENT_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    RUNNER_STATE_ROOT.mkdir(parents=True, exist_ok=True)
    event_dir = EVENT_LOG_ROOT / config.config_id
    state_file = RUNNER_STATE_ROOT / f"{config.config_id}.json"
    if reuse_existing and state_file.is_file():
        try:
            existing = json.loads(state_file.read_text(encoding="utf-8"))
            records = existing.get("records") or []
            event_files = [Path(item) for item in existing.get("event_files") or []]
            expected_records = repeats + warmup
            if (
                len(records) == expected_records
                and len(event_files) == 1
                and event_files[0].is_file()
            ):
                existing["reused_existing_run"] = True
                return existing
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    if state_file.exists():
        state_file.unlink()
    if event_dir.exists():
        shutil.rmtree(event_dir)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run-config",
        config.config_id,
        "--state-file",
        str(state_file),
        "--event-log-dir",
        str(event_dir),
        "--repeats",
        str(repeats),
        "--warmup",
        str(warmup),
    ]
    process = subprocess.Popen(command)
    timed_out = False
    try:
        returncode = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(process)
        returncode = process.wait(timeout=30)
    if state_file.is_file():
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        payload["returncode"] = returncode
        payload["process_timeout"] = timed_out
        return payload
    error = (
        f"配置进程超过 {timeout_seconds} 秒，已记录超时"
        if timed_out
        else f"配置进程退出码 {returncode}，未写出运行状态"
    )
    return {
        "config": config.to_dict(),
        "environment": {},
        "event_files": [],
        "records": _failure_records(config, error, timed_out, repeats, warmup),
        "returncode": returncode,
        "process_timeout": timed_out,
    }


def _numeric_median(values: Iterable[Any]) -> float | None:
    numbers = []
    for value in values:
        if value is None or value == "":
            continue
        number = float(value)
        if math.isfinite(number):
            numbers.append(number)
    return float(statistics.median(numbers)) if numbers else None


def _numeric_pstdev(values: Iterable[Any]) -> float | None:
    numbers = [
        float(value)
        for value in values
        if value is not None and value != "" and math.isfinite(float(value))
    ]
    return float(statistics.pstdev(numbers)) if numbers else None


AGGREGATE_METRICS = (
    "runtime_seconds",
    "shuffle_read_bytes",
    "shuffle_write_bytes",
    "memory_spill_bytes",
    "disk_spill_bytes",
    "gc_time_ms",
    "executor_run_time_ms",
    "task_count",
    "task_p50_ms",
    "task_p95_ms",
    "task_max_ms",
    "stage_work_ms",
    "job_span_ms",
    "slowest_stage_duration_ms",
    "exchange_count",
    "broadcast_join_count",
    "sort_merge_join_count",
)


def build_aggregates(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formal = [row for row in runs if row.get("phase") == "formal"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in formal:
        grouped[str(row["config_id"])].append(row)
    aggregates = []
    for config in experiment_matrix():
        rows = grouped.get(config.config_id, [])
        successes = [row for row in rows if row.get("status") == "success"]
        signatures = sorted(
            {str(row.get("output_signature")) for row in successes if row.get("output_signature")}
        )
        representative = None
        median_runtime = _numeric_median(row.get("runtime_seconds") for row in successes)
        if successes and median_runtime is not None:
            representative = min(
                successes,
                key=lambda row: abs(float(row["runtime_seconds"]) - median_runtime),
            )
        aggregate: dict[str, Any] = {
            **config.to_dict(),
            "formal_runs": len(rows),
            "successful_runs": len(successes),
            "failed_runs": sum(row.get("status") == "failed" for row in rows),
            "timeout_runs": sum(row.get("status") == "timeout" for row in rows),
            "all_success": len(rows) == DEFAULT_REPEATS and len(successes) == DEFAULT_REPEATS,
            "runtime_std_seconds": _numeric_pstdev(
                row.get("runtime_seconds") for row in successes
            ),
            "runtime_min_seconds": (
                min(float(row["runtime_seconds"]) for row in successes)
                if successes
                else None
            ),
            "runtime_max_seconds": (
                max(float(row["runtime_seconds"]) for row in successes)
                if successes
                else None
            ),
            "unique_output_signatures": len(signatures),
            "output_signature": signatures[0] if len(signatures) == 1 else "",
            "output_consistent": len(signatures) == 1,
            "representative_repeat": (
                int(representative["repeat"]) if representative is not None else None
            ),
            "representative_slowest_stage": (
                representative.get("slowest_stage_name") if representative is not None else ""
            ),
        }
        for metric in AGGREGATE_METRICS:
            aggregate[f"median_{metric}"] = _numeric_median(
                row.get(metric) for row in successes
            )
        aggregates.append(aggregate)
    return aggregates


def _relative_change(target: Any, baseline: Any) -> float | None:
    if target is None or baseline is None:
        return None
    baseline = float(baseline)
    if baseline == 0:
        return None
    return (float(target) - baseline) / baseline


def _explanation(
    baseline: Mapping[str, Any],
    target: Mapping[str, Any],
) -> str:
    if not target.get("all_success"):
        return "目标配置存在失败或超时运行，只记录现象，不作性能优劣结论。"
    if not baseline.get("output_consistent") or not target.get("output_consistent"):
        return "同一配置的多次输出校验不一致，实验无效，不能比较性能。"
    if baseline.get("output_signature") != target.get("output_signature"):
        return "两个配置的业务输出校验值不同，输入或执行语义不一致，不能比较性能。"
    b = baseline.get("median_runtime_seconds")
    t = target.get("median_runtime_seconds")
    if b is None or t is None:
        return "缺少可比较的中位耗时。"
    change = (t - b) / b if b else None
    direction = "快" if change is not None and change < 0 else "慢"
    sentence = f"{target['label']} 的中位耗时相对 {baseline['label']}"
    if change is None:
        sentence += f"为 {t:.2f} 秒。"
    else:
        sentence += f"{direction} {abs(change):.1%}（{b:.2f} → {t:.2f} 秒）。"
    stage = target.get("representative_slowest_stage") or "未识别"
    stage_ms = target.get("median_slowest_stage_duration_ms")
    stage_work = target.get("median_stage_work_ms")
    if stage_ms is not None:
        sentence += f" 最慢代表阶段为“{stage}”，耗时 {stage_ms:.0f} ms"
        if stage_work:
            sentence += f"（约占阶段累计耗时 {stage_ms / stage_work:.1%}）"
        sentence += "。"
    evidence = []
    for label, key, unit in (
        ("Shuffle 写", "median_shuffle_write_bytes", "bytes"),
        ("Shuffle 读", "median_shuffle_read_bytes", "bytes"),
        ("内存 Spill", "median_memory_spill_bytes", "bytes"),
        ("磁盘 Spill", "median_disk_spill_bytes", "bytes"),
        ("GC", "median_gc_time_ms", "ms"),
        ("任务 P95", "median_task_p95_ms", "ms"),
    ):
        delta = _relative_change(target.get(key), baseline.get(key))
        if delta is not None and abs(delta) >= 0.05:
            evidence.append((abs(delta), label, delta, target.get(key), baseline.get(key), unit))
    if evidence:
        _, label, delta, target_value, baseline_value, unit = max(evidence)
        sentence += (
            f" 变化最明显的 Event Log 指标是 {label}：{baseline_value:.2f} → "
            f"{target_value:.2f} {unit}（{delta:+.1%}）。"
        )
    else:
        sentence += " Event Log 中 Shuffle、Spill、GC 和任务分位数的变化均不足 5%。"
    sentence += " 两组业务输出校验一致；耗时仅代表本机受控环境。"
    return sentence


def build_comparisons(aggregates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {item["config_id"]: item for item in aggregates}
    rows = []
    for group in REQUIRED_GROUPS:
        group_items = [item for item in aggregates if item["group"] == group]
        baselines = [item for item in group_items if item["is_baseline"]]
        if not baselines:
            continue
        baseline = baselines[0]
        for target in group_items:
            if target["config_id"] == baseline["config_id"]:
                continue
            delta_seconds = _relative_change(
                target.get("median_runtime_seconds"),
                baseline.get("median_runtime_seconds"),
            )
            rows.append(
                {
                    "group": group,
                    "factor": GROUP_FACTORS[group],
                    "baseline_config": baseline["config_id"],
                    "comparison_config": target["config_id"],
                    "baseline_label": baseline["label"],
                    "comparison_label": target["label"],
                    "baseline_median_seconds": baseline.get("median_runtime_seconds"),
                    "comparison_median_seconds": target.get("median_runtime_seconds"),
                    "delta_seconds": delta_seconds,
                    "delta_percent": None if delta_seconds is None else delta_seconds * 100,
                    "baseline_shuffle_write_bytes": baseline.get("median_shuffle_write_bytes"),
                    "comparison_shuffle_write_bytes": target.get("median_shuffle_write_bytes"),
                    "baseline_shuffle_read_bytes": baseline.get("median_shuffle_read_bytes"),
                    "comparison_shuffle_read_bytes": target.get("median_shuffle_read_bytes"),
                    "baseline_memory_spill_bytes": baseline.get("median_memory_spill_bytes"),
                    "comparison_memory_spill_bytes": target.get("median_memory_spill_bytes"),
                    "baseline_disk_spill_bytes": baseline.get("median_disk_spill_bytes"),
                    "comparison_disk_spill_bytes": target.get("median_disk_spill_bytes"),
                    "baseline_gc_time_ms": baseline.get("median_gc_time_ms"),
                    "comparison_gc_time_ms": target.get("median_gc_time_ms"),
                    "baseline_task_p95_ms": baseline.get("median_task_p95_ms"),
                    "comparison_task_p95_ms": target.get("median_task_p95_ms"),
                    "baseline_slowest_stage": baseline.get("representative_slowest_stage"),
                    "comparison_slowest_stage": target.get("representative_slowest_stage"),
                    "result_consistent": (
                        baseline.get("output_consistent")
                        and target.get("output_consistent")
                        and baseline.get("output_signature") == target.get("output_signature")
                    ),
                    "explanation": _explanation(baseline, target),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: Iterable[str]) -> Path:
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return framework.write_csv_file(path, frame[list(columns)])


def _checks(
    runs: list[dict[str, Any]],
    aggregates: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> dict[str, bool]:
    groups = {item.group for item in experiment_matrix()}
    successful_formal = [
        row for row in runs if row.get("phase") == "formal" and row.get("status") == "success"
    ]
    graph_rows = [row for row in successful_formal if row.get("workload") == GRAPH_WORKLOAD]
    skew_rows = [row for row in successful_formal if row.get("workload") == SYNTHETIC_WORKLOAD]
    graph_signatures = {row.get("output_signature") for row in graph_rows if row.get("output_signature")}
    skew_signatures = {row.get("output_signature") for row in skew_rows if row.get("output_signature")}
    graph_inputs = {row.get("input_signature") for row in graph_rows if row.get("input_signature")}
    event_fields = ("shuffle_write_bytes", "task_count", "stage_work_ms", "event_log_sha256")
    return {
        "seven_factor_groups_present": groups == set(REQUIRED_GROUPS),
        "warmup_runs_recorded": all(
            any(
                row.get("config_id") == cfg.config_id and row.get("phase") == "warmup"
                for row in runs
            )
            for cfg in experiment_matrix()
        ),
        "each_config_has_three_formal_runs": all(
            item.get("formal_runs") == DEFAULT_REPEATS for item in aggregates
        ),
        "all_required_runs_successful": all(item.get("all_success") for item in aggregates),
        "graph_input_signature_consistent": len(graph_inputs) == 1,
        "graph_output_signature_consistent": len(graph_signatures) == 1,
        "skew_output_signature_consistent": len(skew_signatures) == 1,
        "event_log_metrics_complete": bool(successful_formal) and all(
            all(row.get(field) not in (None, "", 0) for field in event_fields)
            for row in successful_formal
        ),
        "comparisons_cover_every_nonbaseline_config": len(comparisons)
        == len(experiment_matrix()) - len(REQUIRED_GROUPS),
        "exclusive_resources_declared": True,
    }


def _experiment_groups_payload() -> list[dict[str, Any]]:
    payload = []
    for group in REQUIRED_GROUPS:
        items = [cfg for cfg in experiment_matrix() if cfg.group == group]
        baseline = next(item for item in items if item.is_baseline)
        payload.append(
            {
                "group": group,
                "factor": GROUP_FACTORS[group],
                "description": GROUP_DESCRIPTIONS[group],
                "baseline_config": baseline.config_id,
                "configs": [item.config_id for item in items],
                "levels": [item.level for item in items],
            }
        )
    return payload


def run_official_experiments(
    *,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    results_dir: Path | None = None,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """运行完整 7 因素矩阵并写出正式结果。"""
    if repeats < 3:
        raise ValueError("正式实验每档至少重复 3 次")
    if warmup < 1:
        raise ValueError("正式实验每档至少预热 1 次")
    results_dir = Path(results_dir or RESULTS_DIR)
    graph = framework.load_undirected_projection(TAG)
    graph_signature = graph_input_signature(graph)
    input_info = {
        **graph.input_info,
        "graph_input_signature": graph_signature,
        "workload": GRAPH_WORKLOAD,
        "synthetic_control": {
            "workload": SYNTHETIC_WORKLOAD,
            "rows": SYNTHETIC_ROWS,
            "keys": SYNTHETIC_KEYS,
            "distributions": ["balanced", "hot_key"],
            "hot_key_rule": "90% 行的 key=0，其余键均匀分布",
        },
    }
    scope = framework.ModuleScope.from_tag(TAG)

    runners = []
    all_runs: list[dict[str, Any]] = []
    environment = {}
    for index, config in enumerate(experiment_matrix(), 1):
        print(
            f"[{index:02d}/{len(experiment_matrix())}] {config.group} / {config.config_id} ...",
            flush=True,
        )
        runner = _run_config_in_subprocess(
            config,
            repeats=repeats,
            warmup=warmup,
            timeout_seconds=timeout_seconds,
            reuse_existing=reuse_existing,
        )
        runners.append(runner)
        if runner.get("environment") and not environment:
            environment = dict(runner["environment"])
        event_payload = None
        for event_file in runner.get("event_files") or []:
            event_payload = parse_event_log(event_file)
            break
        input_sig = expected_input_signature(config, graph_signature)
        for record in runner.get("records") or []:
            all_runs.append(
                combine_run_and_event(
                    config,
                    record,
                    event_payload,
                    input_signature=input_sig,
                )
            )

    all_runs.sort(
        key=lambda row: (
            REQUIRED_GROUPS.index(row["group"]),
            [cfg.config_id for cfg in experiment_matrix()].index(row["config_id"]),
            0 if row["phase"] == "warmup" else 1,
            int(row["repeat"]),
        )
    )
    aggregates = build_aggregates(all_runs)
    comparisons = build_comparisons(aggregates)
    checks = _checks(all_runs, aggregates, comparisons)
    status = "success" if all(checks.values()) else "partial"
    environment = {
        **environment,
        "experiment_runner": "isolated Spark application per configuration",
        "repeats": repeats,
        "warmup_runs": warmup,
        "timeout_seconds": timeout_seconds,
        "exclusive_resource_policy": (
            "性能实验逐配置串行运行；不得与模块 2、3 的性能敏感任务并行"
        ),
    }
    result = {
        "environment": environment,
        "experiment_groups": _experiment_groups_payload(),
        "comparisons": comparisons,
        "checks": checks,
        "files": {
            "summary": f"results/{MODULE}/{TAG}_summary.json",
            "runs": f"results/{MODULE}/{TAG}_runs.csv",
            "aggregates": f"results/{MODULE}/{TAG}_aggregates.csv",
            "comparisons": f"results/{MODULE}/{TAG}_comparisons.csv",
        },
    }
    summary_path, payload = framework.write_module_summary(
        module=MODULE,
        tag=TAG,
        scope=scope,
        parameters={
            "matrix_version": "1.0",
            "repeats": repeats,
            "warmup_runs": warmup,
            "timeout_seconds": timeout_seconds,
            "groups": list(REQUIRED_GROUPS),
            "exclusive_resources": True,
            "run_kind": "official",
        },
        input_info=input_info,
        result=result,
        limitations=[
            "耗时只代表本机受控环境，不能外推为集群性能或社交结构结论。",
            "倾斜组是明确标注的合成键分布对照，不是真实用户行为。",
            "local-cluster[2,1,1024] 是本机多 JVM Worker，不等同于独立分布式集群。",
            "原始 Event Log 位于忽略目录，版本库保存逐次解析后的证据与日志 SHA-256。",
            "不同配置的图基准业务输出必须一致；性能差异不能解释为算法结果变化。",
        ],
        script="src/network_lab/spark_experiments.py",
        root=results_dir.parent,
        status=status,
    )
    _write_csv(results_dir / f"{TAG}_runs.csv", all_runs, RUN_COLUMNS)
    aggregate_columns = (
        list(experiment_matrix()[0].to_dict().keys())
        + [
            "formal_runs",
            "successful_runs",
            "failed_runs",
            "timeout_runs",
            "all_success",
            "runtime_std_seconds",
            "runtime_min_seconds",
            "runtime_max_seconds",
            "unique_output_signatures",
            "output_signature",
            "output_consistent",
            "representative_repeat",
            "representative_slowest_stage",
        ]
        + [f"median_{metric}" for metric in AGGREGATE_METRICS]
    )
    _write_csv(results_dir / f"{TAG}_aggregates.csv", aggregates, aggregate_columns)
    comparison_columns = list(comparisons[0].keys()) if comparisons else []
    _write_csv(
        results_dir / f"{TAG}_comparisons.csv",
        comparisons,
        comparison_columns,
    )
    print(f"已写出 {summary_path}", flush=True)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="模块 6 Spark 优化实验室")
    parser.add_argument("--run-all", action="store_true", help="运行完整 7 因素正式矩阵")
    parser.add_argument("--run-config", help="内部参数：在独立 Spark 应用中运行一个配置")
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--event-log-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="复用已完成且记录数、Event Log 完整的配置状态",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.run_config:
        if args.state_file is None or args.event_log_dir is None:
            raise SystemExit("--run-config 需要 --state-file 和 --event-log-dir")
        return run_worker(
            args.run_config,
            state_file=args.state_file,
            event_log_dir=args.event_log_dir,
            repeats=args.repeats,
            warmup=args.warmup,
        )
    if args.run_all:
        run_official_experiments(
            repeats=args.repeats,
            warmup=args.warmup,
            timeout_seconds=args.timeout_seconds,
            reuse_existing=args.resume,
        )
        return 0
    print("请指定 --run-all，或由正式运行器调用 --run-config。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
