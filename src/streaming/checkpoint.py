# -*- coding: utf-8 -*-
"""状态 Checkpoint 的原子保存、完整性与重启恢复。

Checkpoint 目录中的结构：
    manifest.json      校验清单（batch_id、sha256、state_digest、保存时间）
    state.json.gz      压缩的完整状态快照

Spark Structured Streaming 自己的 offset/WAL Checkpoint 与这里的状态快照分开保存；
即使 Spark 在“状态快照已落盘、offset 尚未提交”之间重启并重放同一批事件，
event_id 去重也保证重新应用是幂等的。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.streaming import MODULE_ID, PROTOCOL_VERSION
from src.streaming.state import (
    IncrementalGraphState,
    StateSnapshotError,
    snapshot_json_bytes,
)


class CheckpointCorruptionError(StateSnapshotError):
    """Checkpoint 文件缺失、哈希不匹配或内容损坏。"""


class CheckpointNotFoundError(CheckpointCorruptionError):
    """尚未保存过状态快照。"""


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class CheckpointManager:
    STATE_FILE = "state.json.gz"
    MANIFEST_FILE = "manifest.json"

    def __init__(self, checkpoint_dir: Path | str) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.state_path = self.checkpoint_dir / self.STATE_FILE
        self.manifest_path = self.checkpoint_dir / self.MANIFEST_FILE

    @property
    def state_path_relative(self) -> str:
        return f"{self.checkpoint_dir.name}/{self.STATE_FILE}"

    def exists(self) -> bool:
        return self.state_path.is_file() and self.manifest_path.is_file()

    def save(
        self,
        state: IncrementalGraphState,
        batch_id: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(batch_id, int) or isinstance(batch_id, bool):
            raise ValueError("batch_id 必须是整数")
        snapshot = state.to_snapshot(batch_id=batch_id, metadata=metadata)
        raw_json = snapshot_json_bytes(snapshot)
        compressed = gzip.compress(raw_json, compresslevel=6, mtime=0)
        file_sha = _sha256_hex(compressed)
        manifest = {
            "checkpoint_schema_version": PROTOCOL_VERSION,
            "module": MODULE_ID,
            "dataset": state.dataset,
            "batch_id": batch_id,
            "state_file": self.STATE_FILE,
            "state_sha256": file_sha,
            "state_digest": snapshot["state_digest"],
            "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
                "+00:00", "Z"
            ),
            "edge_count": len(snapshot["edges"]),
            "state_bytes": len(compressed),
            "metadata": dict(metadata or {}),
        }
        _atomic_write_bytes(self.state_path, compressed)
        _atomic_write_bytes(
            self.manifest_path,
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                indent=2,
            ).encode("utf-8"),
        )
        return manifest

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            raise CheckpointNotFoundError("Checkpoint manifest 不存在")
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointCorruptionError("Checkpoint manifest 无法解析") from exc
        if not isinstance(payload, dict):
            raise CheckpointCorruptionError("Checkpoint manifest 不是对象")
        required = (
            "checkpoint_schema_version",
            "module",
            "dataset",
            "batch_id",
            "state_file",
            "state_sha256",
            "state_digest",
        )
        for key in required:
            if key not in payload:
                raise CheckpointCorruptionError(f"Checkpoint manifest 缺少 {key}")
        if payload["checkpoint_schema_version"] != PROTOCOL_VERSION:
            raise CheckpointCorruptionError("Checkpoint schema_version 不兼容")
        if payload["module"] != MODULE_ID:
            raise CheckpointCorruptionError("Checkpoint module 不匹配")
        if payload["state_file"] != self.STATE_FILE:
            raise CheckpointCorruptionError("Checkpoint state_file 非法")
        return payload

    def load_with_manifest(
        self, verify: bool = True
    ) -> tuple[IncrementalGraphState, dict[str, Any]]:
        manifest = self.read_manifest()
        if not self.state_path.is_file():
            raise CheckpointCorruptionError("Checkpoint 状态文件不存在")
        compressed = self.state_path.read_bytes()
        actual_sha = _sha256_hex(compressed)
        if verify and actual_sha != manifest["state_sha256"]:
            raise CheckpointCorruptionError("Checkpoint state_sha256 校验失败")
        try:
            raw_json = gzip.decompress(compressed)
            snapshot = json.loads(raw_json.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointCorruptionError("Checkpoint 状态文件无法解压/解析") from exc
        if not isinstance(snapshot, dict):
            raise CheckpointCorruptionError("Checkpoint 快照不是对象")
        if snapshot.get("dataset") != manifest.get("dataset"):
            raise CheckpointCorruptionError("Checkpoint manifest 与快照 dataset 不一致")
        if snapshot.get("batch_id") != manifest.get("batch_id"):
            raise CheckpointCorruptionError("Checkpoint manifest 与快照 batch_id 不一致")
        state = IncrementalGraphState.from_snapshot(snapshot)
        if state.edge_state_digest() != manifest.get("state_digest"):
            raise CheckpointCorruptionError("Checkpoint state_digest 与 manifest 不一致")
        return state, manifest

    def load(self, verify: bool = True) -> IncrementalGraphState:
        state, _ = self.load_with_manifest(verify=verify)
        return state
