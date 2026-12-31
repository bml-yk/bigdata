# -*- coding: utf-8 -*-
"""模块 7 页面注入控制：在 Kafka 可用时真实写入合成测试事件。

设计边界：
- 注入按钮只用于测试，写入独立的演示 topic，不修改正式实验结果包；
- 页面渲染时实时检查 Kafka broker 是否可达，不再使用静态固定的
  ``service_available=false``；
- 若 broker 不可达、缺少 kafka-python 或通过环境变量禁用写操作，按钮自动
  禁用并显示原因，核心大屏仍可正常打开；
- 所有写入 Kafka 的合法事件均显式标记 ``is_synthetic=true``，并写入本地
  注入账本供页面回显；不代表真实关系变化。
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNTIME_ROOT = ROOT / ".env" / "incremental_runtime" / "dashboard_injections"
DEFAULT_DEMO_TOPIC = "module7-dashboard-demo-events"
DEMO_DATASET = "livejournal_e1"
DEMO_SRC = 990000001
DEMO_DST = 990000002

FAULT_LABELS: dict[str, str] = {
    "same_add_repeated": "同一 add 重复发送",
    "same_delete_repeated": "同一 delete 重复发送",
    "delete_before_add": "删除先于新增到达",
    "old_version_late": "旧版本晚于新版本到达",
    "out_of_order_merge": "乱序版本合并",
    "newer_version_supersedes": "更高版本覆盖旧删除状态",
    "delete_tombstone": "删除事件与 tombstone",
    "reciprocity_change": "互惠关系增量更新",
    "version_conflict": "同版本冲突拒绝",
    "invalid_endpoint_or_missing_field": "非法端点/缺失字段/类型错误",
    "invalid_operation": "非法 operation",
}
LABEL_TO_FAULT = {label: key for key, label in FAULT_LABELS.items()}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _bootstrap_from_summary(summary: Mapping[str, Any] | None) -> str:
    env_value = os.environ.get("KAFKA_BOOTSTRAP_SERVERS")
    if env_value:
        return env_value.split(",")[0].strip()
    if isinstance(summary, Mapping):
        kafka_info = summary.get("kafka") or {}
        if isinstance(kafka_info, Mapping) and kafka_info.get("bootstrap_servers"):
            return str(kafka_info["bootstrap_servers"]).split(",")[0].strip()
    return "127.0.0.1:9092"


def _topic_from_summary(summary: Mapping[str, Any] | None) -> str:
    env_value = os.environ.get("MODULE7_INJECTION_TOPIC")
    if env_value:
        return env_value.strip()
    return DEFAULT_DEMO_TOPIC


def _parse_host_port(bootstrap_servers: str) -> tuple[str, int]:
    first = bootstrap_servers.split(",")[0].strip()
    if first.startswith("["):
        host, _, port_text = first.rpartition("]:")
        return host.lstrip("["), int(port_text)
    host, _, port_text = first.rpartition(":")
    if not host:
        return first, 9092
    return host, int(port_text)


def get_status(
    summary: Mapping[str, Any] | None = None,
    *,
    check_broker: bool = True,
    timeout: float = 0.35,
) -> dict[str, Any]:
    """实时检查注入控制是否可用；页面不依赖固定 false 字段。"""
    bootstrap = _bootstrap_from_summary(summary)
    topic = _topic_from_summary(summary)
    disabled_flag = os.environ.get("MODULE7_DISABLE_INJECTION", "").strip().lower()
    if disabled_flag in {"1", "true", "yes", "on"}:
        return {
            "available": False,
            "reason": "disabled_by_env",
            "message": "已通过环境变量 MODULE7_DISABLE_INJECTION 禁用测试注入写操作。",
            "bootstrap_servers": bootstrap,
            "topic": topic,
            "test_only": True,
            "checked_at": utc_now_iso(),
        }
    if importlib.util.find_spec("kafka") is None:
        return {
            "available": False,
            "reason": "client_missing",
            "message": "未安装 kafka-python，无法执行测试事件注入。",
            "bootstrap_servers": bootstrap,
            "topic": topic,
            "test_only": True,
            "checked_at": utc_now_iso(),
        }
    if check_broker:
        try:
            host, port = _parse_host_port(bootstrap)
            with socket.create_connection((host, port), timeout=timeout):
                pass
        except (OSError, ValueError):
            return {
                "available": False,
                "reason": "broker_unreachable",
                "message": f"Kafka broker {bootstrap} 不可达，测试注入按钮已禁用。",
                "bootstrap_servers": bootstrap,
                "topic": topic,
                "test_only": True,
                "checked_at": utc_now_iso(),
            }
    return {
        "available": True,
        "reason": "ok",
        "message": (
            f"Kafka broker {bootstrap} 可达；测试注入将写入独立演示 topic "
            f"{topic}，不会修改正式实验结果。"
        ),
        "bootstrap_servers": bootstrap,
        "topic": topic,
        "test_only": True,
        "checked_at": utc_now_iso(),
    }


def _state_path(runtime_root: Path | str | None) -> Path:
    root = Path(
        runtime_root
        or os.environ.get("MODULE7_INJECTION_RUNTIME_ROOT")
        or DEFAULT_RUNTIME_ROOT
    )
    return root / "injection_state.json"


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("seq", 0)
                data.setdefault("versions", {})
                data.setdefault("history", [])
                return data
        except (OSError, ValueError):
            pass
    return {"seq": 0, "versions": {}, "history": []}


def _write_state_atomic(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(dict(state), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_last_injection(
    runtime_root: Path | str | None = None,
) -> dict[str, Any] | None:
    state = _load_state(_state_path(runtime_root))
    last = state.get("last_injection")
    return last if isinstance(last, dict) else None


def normalize_fault_type(fault_type: str | None) -> str:
    text = str(fault_type or "").strip()
    if text in FAULT_LABELS:
        return text
    if text in LABEL_TO_FAULT:
        return LABEL_TO_FAULT[text]
    lowered = text.lower()
    if lowered in FAULT_LABELS:
        return lowered
    if "delete" in lowered and "repeat" in lowered:
        return "same_delete_repeated"
    if "repeat" in lowered:
        return "same_add_repeated"
    if "invalid_operation" in lowered or "非法 operation" in text:
        return "invalid_operation"
    if "invalid" in lowered or "非法" in text:
        return "invalid_endpoint_or_missing_field"
    if "tombstone" in lowered or "delete" in lowered:
        return "delete_tombstone"
    return "same_add_repeated"


def _build_demo_events(
    fault_type: str,
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """构造 1-2 条确定性合成演示事件；返回事件列表和新的 seq。"""
    seq = int(state.get("seq", 0))
    versions = dict(state.get("versions") or {})

    def next_event_id() -> str:
        nonlocal seq
        seq += 1
        return f"evt-dashboard-{seq:04d}-{uuid.uuid4().hex[:6]}"

    def next_version(key: str, offset: int = 1) -> int:
        current = int(versions.get(key, 0))
        return current + offset

    def commit_version(key: str, version: int) -> None:
        versions[key] = max(int(versions.get(key, 0)), int(version))

    def make_event(
        *,
        src: int = DEMO_SRC,
        dst: int = DEMO_DST,
        operation: str = "add",
        version: int | None = None,
        event_id: str | None = None,
        is_synthetic: bool = True,
        omit_version: bool = False,
    ) -> dict[str, Any]:
        key = f"{src}|{dst}"
        if version is None:
            version = next_version(key)
        payload: dict[str, Any] = {
            "event_id": event_id or next_event_id(),
            "dataset": DEMO_DATASET,
            "operation": operation,
            "src": src,
            "dst": dst,
            "event_time": utc_now_iso(),
            "is_synthetic": bool(is_synthetic),
        }
        if not omit_version:
            payload["version"] = int(version)
        commit_version(key, int(version))
        return payload

    key = f"{DEMO_SRC}|{DEMO_DST}"
    reverse_key = f"{DEMO_DST}|{DEMO_SRC}"
    current = int(versions.get(key, 0))

    if fault_type == "same_add_repeated":
        first = make_event(operation="add", version=current + 1)
        events = [first, dict(first)]
    elif fault_type == "same_delete_repeated":
        first = make_event(operation="delete", version=current + 1)
        events = [first, dict(first)]
    elif fault_type == "delete_before_add":
        delete_event = make_event(operation="delete", version=current + 2)
        add_event = make_event(operation="add", version=current + 1)
        events = [delete_event, add_event]
    elif fault_type == "old_version_late":
        fresh = make_event(operation="add", version=current + 2)
        stale = make_event(operation="add", version=current + 1)
        events = [fresh, stale]
    elif fault_type == "out_of_order_merge":
        add_event = make_event(operation="add", version=current + 1)
        delete_event = make_event(operation="delete", version=current + 2)
        events = [delete_event, add_event]
    elif fault_type == "newer_version_supersedes":
        delete_event = make_event(operation="delete", version=current + 1)
        add_event = make_event(operation="add", version=current + 2)
        events = [delete_event, add_event]
    elif fault_type == "reciprocity_change":
        forward = make_event(operation="add", version=next_version(key))
        backward = make_event(
            src=DEMO_DST,
            dst=DEMO_SRC,
            operation="add",
            version=next_version(reverse_key),
        )
        events = [forward, backward]
    elif fault_type == "version_conflict":
        first = make_event(operation="add", version=current + 1)
        second = make_event(operation="add", version=current + 1)
        events = [first, second]
    elif fault_type == "invalid_endpoint_or_missing_field":
        # 非法端点负例：负 src 会被协议拒绝；其余字段保持结构完整便于定位。
        events = [make_event(src=-1, operation="add", version=current + 1)]
    elif fault_type == "invalid_operation":
        events = [make_event(operation="upsert", version=current + 1)]
    else:
        operation = "delete" if "delete" in fault_type else "add"
        events = [make_event(operation=operation, version=current + 1)]

    state["seq"] = seq
    state["versions"] = versions
    return events, seq


def inject_fault_event(
    fault_type: str | None,
    summary: Mapping[str, Any] | None = None,
    *,
    runtime_root: Path | str | None = None,
    topic: str | None = None,
    publisher: Any | None = None,
) -> dict[str, Any]:
    """向独立演示 Kafka topic 写入一组合成测试事件并记录账本。

    传入 ``publisher`` 时用于测试替身；默认使用真实 KafkaEventPublisher，
    写入前自动确保 4 分区演示 topic 存在。
    """
    category = normalize_fault_type(fault_type)
    label = FAULT_LABELS.get(category, category)
    bootstrap = _bootstrap_from_summary(summary)
    topic_name = topic or _topic_from_summary(summary)
    state_path = _state_path(runtime_root)
    state = _load_state(state_path)
    events, _ = _build_demo_events(category, state)

    created_publisher = False
    own_publisher = publisher is None
    try:
        if own_publisher:
            from src.streaming.kafka_adapter import (
                KafkaEventPublisher,
                ensure_topic,
            )

            ensure_topic(
                bootstrap,
                topic_name,
                partitions=4,
                replication_factor=1,
                client_id=f"module7-dashboard-admin-{uuid.uuid4().hex[:8]}",
            )
            publisher = KafkaEventPublisher(
                bootstrap,
                topic_name,
                client_id=f"module7-dashboard-inject-{uuid.uuid4().hex[:8]}",
            )
            created_publisher = True
        records = []
        for event in events:
            meta = publisher.publish(event)
            records.append(
                {
                    "event_id": event.get("event_id"),
                    "dataset": event.get("dataset"),
                    "operation": event.get("operation"),
                    "src": event.get("src"),
                    "dst": event.get("dst"),
                    "version": event.get("version"),
                    "is_synthetic": event.get("is_synthetic"),
                    "partition": meta.get("partition"),
                    "offset": meta.get("offset"),
                    "topic": meta.get("topic", topic_name),
                    "key": meta.get("key"),
                }
            )
        result = {
            "ok": True,
            "test_only": True,
            "fault_type": category,
            "label": label,
            "bootstrap_servers": bootstrap,
            "topic": (records[0]["topic"] if records else topic_name),
            "published_count": len(records),
            "records": records,
            "injected_at": utc_now_iso(),
            "note": "合成测试事件注入，不代表真实关系变化；写入独立演示 topic。",
        }
    except Exception as exc:  # noqa: BLE001 - 页面需要回显可读错误而不是崩溃
        result = {
            "ok": False,
            "test_only": True,
            "fault_type": category,
            "label": label,
            "bootstrap_servers": bootstrap,
            "topic": topic_name,
            "published_count": 0,
            "records": [],
            "injected_at": utc_now_iso(),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if created_publisher and publisher is not None:
            try:
                publisher.close()
            except Exception:
                pass

    state["last_injection"] = result
    history = list(state.get("history") or [])
    history.append(
        {
            "fault_type": category,
            "ok": bool(result.get("ok")),
            "published_count": int(result.get("published_count") or 0),
            "injected_at": result.get("injected_at"),
            "topic": result.get("topic"),
        }
    )
    state["history"] = history[-20:]
    try:
        _write_state_atomic(state_path, state)
    except OSError:
        # 写账本失败不影响 Kafka 已发布事实；页面仍回显本次结果。
        pass
    return result
