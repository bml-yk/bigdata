# -*- coding: utf-8 -*-
"""模块 7 正式结果文件校验：schema、零差异、故障覆盖和 JSON 安全。"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from src.streaming import MODULE_ID, PROTOCOL_VERSION
from src.streaming.pipeline import REQUIRED_FAULT_CATEGORIES


ABS_PATH_PATTERNS = (
    re.compile(r"(?<![\w])(?:[A-Za-z]:[\\/][^\"'\s,;，。]*)"),
    re.compile(r"(?<![\w:/])/(?:Users|home|tmp|var|mnt|opt)/[^\"'\s,;，。]*"),
)
REQUIRED_RECONCILIATION_FIELDS = (
    "active_edges",
    "node_count",
    "in_degree_sum",
    "out_degree_sum",
    "reciprocal_pairs",
    "community_internal_edges",
    "community_cross_edges",
    "duplicate_events",
    "stale_events",
    "invalid_events",
    "version_conflict_events",
    "edge_state_digest",
)


def _reject_constant(value: str):
    raise ValueError(f"JSON 不允许 {value}")


def _load_json_strict(path: Path) -> dict[str, Any]:
    payload = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} 不是 JSON 对象")
    return payload


def _walk_strings(value: Any, path: str = "$"):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _walk_strings(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_strings(child, f"{path}[{index}]")


def _find_non_finite(value: Any, path: str = "$") -> list[str]:
    problems = []
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{path}: 非有限浮点数")
    elif isinstance(value, dict):
        for key, child in value.items():
            problems.extend(_find_non_finite(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            problems.extend(_find_non_finite(child, f"{path}[{index}]"))
    return problems


def find_absolute_paths(value: Any) -> list[str]:
    hits = []
    for path, text in _walk_strings(value):
        if any(pattern.search(text) for pattern in ABS_PATH_PATTERNS):
            hits.append(f"{path}: {text}")
    return hits


def validate_result_bundle(results_dir: Path | str) -> dict[str, Any]:
    base_dir = Path(results_dir)
    required_files = ("summary.json", "reconciliation.json", "fault_scenarios.json")
    errors: list[str] = []
    loaded: dict[str, dict[str, Any]] = {}
    for filename in required_files:
        path = base_dir / filename
        if not path.is_file():
            errors.append(f"缺少 results/incremental/{filename}")
            continue
        try:
            payload = _load_json_strict(path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            errors.append(f"{filename} 无法解析：{exc}")
            continue
        loaded[filename] = payload
        errors.extend(_find_non_finite(payload, filename))
        for hit in find_absolute_paths(payload):
            errors.append(f"{filename} 含机器绝对路径：{hit}")

    if errors:
        return {"valid": False, "errors": errors}

    summary = loaded["summary.json"]
    reconciliation = loaded["reconciliation.json"]
    fault = loaded["fault_scenarios.json"]

    for name, payload in loaded.items():
        if payload.get("schema_version") != PROTOCOL_VERSION:
            errors.append(f"{name}: schema_version 不是 {PROTOCOL_VERSION}")
        if payload.get("module") != MODULE_ID:
            errors.append(f"{name}: module 不匹配")

    if summary.get("dataset") != "livejournal" or summary.get("tag") != "livejournal_e1":
        errors.append("summary: dataset/tag 口径不符")
    if summary.get("graph_scope") != "sample":
        errors.append("summary: livejournal_e1 必须标记为 sample")
    if summary.get("synthetic_event_experiment") is not True:
        errors.append("summary: 必须明确 synthetic_event_experiment=true")
    for key in (
        "status",
        "inputs",
        "parameters",
        "protocol",
        "kafka",
        "stream_metrics",
        "fault_injection",
        "checkpoint",
        "reconciliation",
        "known_limitations",
        "run_command",
    ):
        if key not in summary:
            errors.append(f"summary: 缺少字段 {key}")
    if summary.get("known_limitations") in (None, []):
        errors.append("summary: 缺少已知限制")

    if reconciliation.get("status") != "PASS":
        errors.append(f"reconciliation: status={reconciliation.get('status')}，不为 PASS")
    if reconciliation.get("total_differences") != 0:
        errors.append(
            f"reconciliation: total_differences={reconciliation.get('total_differences')}，不为 0"
        )
    if reconciliation.get("completeness") != "complete":
        errors.append("reconciliation: completeness 不是 complete")
    items = reconciliation.get("items") or []
    item_fields = {item.get("field") for item in items if isinstance(item, dict)}
    for field in REQUIRED_RECONCILIATION_FIELDS:
        if field not in item_fields:
            errors.append(f"reconciliation: 缺少对账项 {field}")
    for item in items:
        if not isinstance(item, dict) or item.get("status") != "PASS":
            errors.append(f"reconciliation: 对账项未通过 {item}")
        elif item.get("difference") != 0:
            errors.append(f"reconciliation: 对账项差异不为 0 {item.get('field')}")

    stream_metrics = summary.get("stream_metrics") or {}
    if stream_metrics.get("community_status") != "available":
        errors.append("summary: 固定社区归属必须可用")
    if stream_metrics.get("in_degree_sum") != stream_metrics.get("active_edges"):
        errors.append("summary: 入度总和不等于有效边数")
    if stream_metrics.get("out_degree_sum") != stream_metrics.get("active_edges"):
        errors.append("summary: 出度总和不等于有效边数")
    internal = stream_metrics.get("community_internal_edges")
    cross = stream_metrics.get("community_cross_edges")
    if not isinstance(internal, int) or not isinstance(cross, int):
        errors.append("summary: 社区内部/跨社区边数缺失")
    elif internal + cross != stream_metrics.get("active_edges"):
        errors.append("summary: 社区内部边 + 跨社区边不等于有效边数")

    groups = fault.get("fault_groups") or []
    categories = {group.get("category") for group in groups if isinstance(group, dict)}
    for category in REQUIRED_FAULT_CATEGORIES:
        if category not in categories:
            errors.append(f"fault_scenarios: 缺少故障类别 {category}")
    if fault.get("status") != "PASS" or fault.get("all_expected_outcomes_matched") is not True:
        errors.append("fault_scenarios: 故障预期未全部命中")
    trace = fault.get("event_trace") or []
    if not trace:
        errors.append("fault_scenarios: event_trace 为空")
    for entry in trace:
        if not isinstance(entry, dict):
            errors.append("fault_scenarios: event_trace 项不是对象")
            continue
        raw = entry.get("raw_event")
        if not isinstance(raw, dict):
            errors.append("fault_scenarios: event_trace 缺少 raw_event")
            continue
        if entry.get("actual_status") != entry.get("expected_status"):
            errors.append(f"fault_scenarios: 事件 {entry.get('inject_seq')} 预期/实际状态不一致")
        if entry.get("actual_status") != "invalid" and raw.get("is_synthetic") is not True:
            errors.append(f"fault_scenarios: 合法事件 {entry.get('event_id')} 未标记 is_synthetic=true")

    if summary.get("status") != "PASS":
        errors.append(f"summary: status={summary.get('status')}，不为 PASS")
    if summary.get("fault_experiment_status") != "PASS":
        errors.append("summary: fault_experiment_status 不为 PASS")
    if (summary.get("reconciliation") or {}).get("status") != "PASS":
        errors.append("summary: 内嵌 reconciliation 不为 PASS")

    # 正式结果必须是真实 Kafka 接入 + Spark Structured Streaming Kafka source，
    # 不能用本地文件 Topic 回退结果冒充正式 PASS。
    kafka_info = summary.get("kafka") or {}
    if kafka_info.get("broker_used") is not True:
        errors.append("summary: kafka.broker_used 不是 true，未接入真实 Kafka broker")
    if kafka_info.get("mode") != "kafka":
        errors.append("summary: kafka.mode 不是 kafka")
    if not kafka_info.get("topic"):
        errors.append("summary: 缺少真实 Kafka topic 名称")
    kafka_replay = kafka_info.get("offset_replay") or {}
    if kafka_replay.get("transport") != "kafka" or kafka_replay.get("verified") is not True:
        errors.append("summary: 缺少通过真实 Kafka 位点重放验证")
    parameters = summary.get("parameters") or {}
    if parameters.get("spark_source") != "kafka":
        errors.append("summary: parameters.spark_source 不是 kafka")
    spark_info = (summary.get("streaming") or {}).get("spark") or {}
    if spark_info.get("source") != "spark_structured_streaming_kafka":
        errors.append("summary: Spark 流处理 source 不是 kafka")
    check_map = {
        item.get("name"): item for item in (reconciliation.get("checks") or [])
        if isinstance(item, dict)
    }
    kafka_check = check_map.get("kafka_offset_replay")
    if not isinstance(kafka_check, dict) or kafka_check.get("status") != "PASS":
        errors.append("reconciliation: kafka_offset_replay 检查未通过")
    elif kafka_check.get("transport") != "kafka":
        errors.append("reconciliation: kafka_offset_replay 不是真实 Kafka 传输")
    spark_check = check_map.get("spark_streaming_stop_restart")
    if not isinstance(spark_check, dict) or spark_check.get("verified") is not True:
        errors.append("reconciliation: spark_streaming_stop_restart 未验证")
    elif spark_check.get("source") != "kafka":
        errors.append("reconciliation: spark_streaming_stop_restart 不是 Kafka source")
    commit_check = check_map.get("commit_window_idempotency")
    if not isinstance(commit_check, dict) or commit_check.get("status") != "PASS":
        errors.append("reconciliation: commit_window_idempotency 检查未通过")
    else:
        if commit_check.get("verified") is not True:
            errors.append("reconciliation: 提交窗口幂等验证未标记 verified")
        if not commit_check.get("skipped_already_processed_offsets"):
            errors.append("reconciliation: 提交窗口重放未跳过已处理 Kafka offset")
        if commit_check.get("applied_events") != 0:
            errors.append("reconciliation: 提交窗口重放不应再次应用事件")
        if (
            commit_check.get("total_events_before")
            != commit_check.get("total_events_after")
            or commit_check.get("duplicate_events_before")
            != commit_check.get("duplicate_events_after")
        ):
            errors.append(
                "reconciliation: 提交窗口重放改变了 total_events/duplicate_events"
            )
    checkpoint = summary.get("checkpoint") or {}
    stream_metrics = summary.get("stream_metrics") or {}
    processed_offsets = checkpoint.get("processed_kafka_offsets")
    if not isinstance(processed_offsets, dict) or not processed_offsets:
        errors.append("summary: 缺少 processed_kafka_offsets 位点账本")
    elif checkpoint.get("processed_kafka_offsets_count") != stream_metrics.get(
        "total_events"
    ):
        errors.append(
            "summary: processed_kafka_offsets_count 与流式 total_events 不一致"
        )
    commit_info = checkpoint.get("commit_window")
    if not isinstance(commit_info, dict) or commit_info.get("verified") is not True:
        errors.append("summary: checkpoint.commit_window 未验证通过")

    return {
        "valid": not errors,
        "errors": errors,
        "summary": summary,
        "reconciliation": reconciliation,
        "fault_scenarios": fault,
    }


def assert_valid_result_bundle(results_dir: Path | str) -> dict[str, Any]:
    result = validate_result_bundle(results_dir)
    if not result["valid"]:
        raise AssertionError("模块 7 结果校验失败：" + "；".join(result["errors"]))
    return result
