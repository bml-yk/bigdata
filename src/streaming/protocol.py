# -*- coding: utf-8 -*-
"""关系新增/删除事件协议：字段校验、关系键和稳定分区。

所有进入模块 7 的事件都必须显式标记 ``is_synthetic=True``。真实图边只作为
批处理基线，不会被伪装成真实历史事件。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from src.streaming import MODULE_ID, PROTOCOL_VERSION


EVENT_FIELDS = (
    "event_id",
    "dataset",
    "operation",
    "src",
    "dst",
    "version",
    "event_time",
    "is_synthetic",
)
REQUIRED_FIELDS = EVENT_FIELDS
DEFAULT_ALLOWED_DATASETS = (
    "facebook",
    "livejournal",
    "livejournal_e1",
    "incremental_demo",
)
OPERATIONS = ("add", "delete")

_EVENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_DATASET_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_EVENT_TIME_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)$"
)


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    event: dict[str, Any] | None = None
    errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def error_codes(self) -> list[str]:
        return list(self.errors)


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_event_time(value: Any) -> str | None:
    """校验并规范化 ISO-8601 UTC 时间字符串。"""
    if not isinstance(value, str) or not _EVENT_TIME_PATTERN.match(value):
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        return None
    return parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def validate_event(
    raw: Any,
    allowed_datasets: Iterable[str] | None = None,
) -> ValidationResult:
    """按模块 7 最小事件协议校验一条事件，不修改原始对象。"""
    if not isinstance(raw, Mapping):
        return ValidationResult(False, errors=("NOT_AN_OBJECT",))

    permitted = tuple(allowed_datasets or DEFAULT_ALLOWED_DATASETS)
    errors: list[str] = []
    for name in REQUIRED_FIELDS:
        if name not in raw:
            errors.append(f"MISSING_FIELD:{name}")

    event_id = raw.get("event_id")
    if "event_id" in raw and (
        not isinstance(event_id, str) or not _EVENT_ID_PATTERN.match(event_id)
    ):
        errors.append("INVALID_EVENT_ID")

    dataset = raw.get("dataset")
    if "dataset" in raw:
        if not isinstance(dataset, str) or not _DATASET_PATTERN.match(dataset):
            errors.append("INVALID_DATASET")
        elif dataset not in permitted:
            errors.append("UNSUPPORTED_DATASET")

    operation = raw.get("operation")
    if "operation" in raw and operation not in OPERATIONS:
        errors.append("INVALID_OPERATION")

    src = raw.get("src")
    dst = raw.get("dst")
    if "src" in raw and (not _is_plain_int(src) or src < 0):
        errors.append("INVALID_SRC")
    if "dst" in raw and (not _is_plain_int(dst) or dst < 0):
        errors.append("INVALID_DST")
    if (
        "src" in raw
        and "dst" in raw
        and _is_plain_int(src)
        and _is_plain_int(dst)
        and src >= 0
        and dst >= 0
        and src == dst
    ):
        errors.append("SELF_LOOP")

    version = raw.get("version")
    if "version" in raw and (not _is_plain_int(version) or version < 1):
        errors.append("INVALID_VERSION")

    event_time_value = raw.get("event_time")
    event_time = None
    if "event_time" in raw:
        event_time = parse_event_time(event_time_value)
        if event_time is None:
            errors.append("INVALID_EVENT_TIME")

    if "is_synthetic" in raw and raw.get("is_synthetic") is not True:
        errors.append("IS_SYNTHETIC_MUST_BE_TRUE")

    if errors:
        return ValidationResult(False, errors=tuple(dict.fromkeys(errors)))

    event = {
        "event_id": event_id,
        "dataset": dataset,
        "operation": operation,
        "src": src,
        "dst": dst,
        "version": version,
        "event_time": event_time,
        "is_synthetic": True,
    }
    return ValidationResult(True, event=event)


def relation_key(event_or_dataset: Mapping[str, Any] | str, src=None, dst=None) -> str:
    """返回稳定关系键：dataset + src + dst（有向，不能交换端点）。"""
    if isinstance(event_or_dataset, Mapping):
        dataset = event_or_dataset["dataset"]
        src = event_or_dataset["src"]
        dst = event_or_dataset["dst"]
    else:
        dataset = event_or_dataset
    return f"{dataset}|{int(src)}|{int(dst)}"


def partition_for_key(key: str, partitions: int) -> int:
    """稳定关系键分区；不依赖 Python 内置 hash 的随机盐。"""
    if not _is_plain_int(partitions) or partitions < 1:
        raise ValueError("partitions 必须是正整数")
    digest = hashlib.blake2b(str(key).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % partitions


def partition_for_event(event: Mapping[str, Any], partitions: int) -> int:
    """合法事件按关系键分区；非法事件按兜底键分区，仍能进入校验链路。"""
    dataset = event.get("dataset")
    src = event.get("src")
    dst = event.get("dst")
    if (
        isinstance(dataset, str)
        and _DATASET_PATTERN.match(dataset)
        and _is_plain_int(src)
        and _is_plain_int(dst)
    ):
        key = relation_key(dataset, src, dst)
    else:
        event_id = event.get("event_id")
        key = f"invalid|{event_id if isinstance(event_id, str) else 'missing'}"
    return partition_for_key(key, partitions)


def make_event(
    *,
    event_id: str,
    dataset: str,
    operation: str,
    src: int,
    dst: int,
    version: int,
    event_time: str,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """构造协议事件；调用方仍需自行校验或交给状态机校验。"""
    return {
        "event_id": event_id,
        "dataset": dataset,
        "operation": operation,
        "src": int(src),
        "dst": int(dst),
        "version": int(version),
        "event_time": event_time,
        "is_synthetic": bool(is_synthetic),
    }


def canonical_event_json(event: Mapping[str, Any]) -> str:
    """稳定事件 JSON 字符串，用于格式化与摘要。"""
    return json.dumps(dict(event), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def protocol_metadata() -> dict[str, Any]:
    """写入结果文件的协议元数据。"""
    return {
        "schema_version": PROTOCOL_VERSION,
        "module": MODULE_ID,
        "event_fields": list(EVENT_FIELDS),
        "operations": list(OPERATIONS),
        "relation_partition_key": "dataset|src|dst",
        "synthetic_flag_required": True,
    }
