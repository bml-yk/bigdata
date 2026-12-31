# -*- coding: utf-8 -*-
"""Shared graph input, contracts, and result IO for network experiment modules 1 through 7."""
from __future__ import annotations

import json
import math
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "results"
PARQUET_ROOT = PROJECT_ROOT / "data" / "parquet"
DERIVED_PARQUET_ROOT = PARQUET_ROOT / "_derived"
SCHEMA_PATH = PROJECT_ROOT / "contracts" / "network-module-result-v1.schema.json"

SCHEMA_VERSION = "1.0"
MODULE_IDS = (
    "bowtie",
    "resilience",
    "propagation",
    "aggregation",
    "link_prediction",
    "spark_lab",
    "incremental",
)
GRAPH_VIEW_DIRECTED = "directed"
GRAPH_VIEW_UNDIRECTED_PROJECTION = "undirected_projection"
GRAPH_VIEWS = (GRAPH_VIEW_DIRECTED, GRAPH_VIEW_UNDIRECTED_PROJECTION)


@dataclass(frozen=True)
class ModuleScope:
    """Dataset scope inherited from an existing cleaned-parquet summary."""

    dataset: str
    tag: str
    graph_scope: str
    graph_type: str
    sample_frac: float | None = None
    sample_mode: str | None = None

    @classmethod
    def from_tag(
        cls,
        tag: str,
        results_root: Path = RESULTS_ROOT,
    ) -> "ModuleScope":
        summary_path = Path(results_root) / f"{tag}_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"缺少输入范围说明：{summary_path}")
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"无法读取输入范围说明：{summary_path}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"输入范围说明必须是对象：{summary_path}")

        fraction = payload.get("sample_frac")
        if fraction is not None:
            fraction = float(fraction)
            if not math.isfinite(fraction) or fraction <= 0 or fraction > 1:
                raise ValueError(f"sample_frac 非法：{fraction}")
        dataset = payload.get("dataset") or str(tag).split("_", 1)[0]
        graph_type = payload.get("graph_type") or (
            "directed" if dataset == "livejournal" else "undirected"
        )
        scope = (
            "full"
            if fraction is None or fraction >= 1.0
            else "sample"
        )
        return cls(
            dataset=str(dataset),
            tag=str(payload.get("tag") or tag),
            graph_scope=scope,
            graph_type=str(graph_type),
            sample_frac=fraction,
            sample_mode=payload.get("sample_mode"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphInput:
    """公共图输入：节点、清洗后的边和可追溯的输入汇总。"""

    tag: str
    dataset: str
    view: str
    directed: bool
    nodes: np.ndarray
    edges: pd.DataFrame
    input_info: dict[str, Any]


def resolve_parquet_root(raw_path: str | Path = PARQUET_ROOT) -> Path:
    """接受仓库根目录、data/parquet 或 parquet 根目录，返回 parquet 根目录。"""
    candidate = Path(raw_path).expanduser().resolve()
    if (candidate / "data" / "parquet").is_dir():
        candidate = candidate / "data" / "parquet"
    elif (candidate / "parquet").is_dir():
        candidate = candidate / "parquet"
    if not candidate.is_dir():
        raise FileNotFoundError(f"找不到 Parquet 根目录：{candidate}")
    return candidate


def _logical_parquet_path(parquet_root: Path, path: Path) -> str:
    resolved_root = Path(parquet_root).resolve()
    resolved_path = Path(path).resolve()
    try:
        relative = resolved_path.relative_to(resolved_root)
    except ValueError:
        relative = Path(resolved_path.name)
    return "data/parquet/" + relative.as_posix()


def load_graph(
    tag: str,
    *,
    view: str,
    parquet_root: str | Path = PARQUET_ROOT,
) -> GraphInput:
    """公共图读取入口；必须显式指定 directed 或 undirected_projection。

    - directed：保留 src -> dst 方向，删除自环和完全重复的 (src, dst)；
    - undirected_projection：删除自环，规范端点为 (min(src,dst), max(src,dst))，
      再按无序节点对去重。

    返回节点 ID 升序的 int64 数组、已清洗的规范边表，以及输入清理和来源信息。
    """
    if view not in GRAPH_VIEWS:
        raise ValueError(
            "view 必须是 %s 或 %s：%r" % (GRAPH_VIEW_DIRECTED, GRAPH_VIEW_UNDIRECTED_PROJECTION, view)
        )
    parquet_root = resolve_parquet_root(parquet_root)
    tag = str(tag)
    edges_dir = parquet_root / tag / "edges"
    vertices_dir = parquet_root / tag / "vertices"
    if not edges_dir.is_dir():
        raise FileNotFoundError(f"找不到输入边表：{edges_dir}")

    edge_table = pq.read_table(str(edges_dir), columns=["src", "dst"])
    raw_src = np.asarray(edge_table["src"].to_numpy(zero_copy_only=False), dtype=np.int64)
    raw_dst = np.asarray(edge_table["dst"].to_numpy(zero_copy_only=False), dtype=np.int64)
    raw_rows = int(len(raw_src))

    if vertices_dir.is_dir():
        vertex_table = pq.read_table(str(vertices_dir), columns=["id"])
        vertex_ids = np.unique(
            np.asarray(vertex_table["id"].to_numpy(zero_copy_only=False), dtype=np.int64)
        )
    else:
        vertex_ids = np.empty(0, dtype=np.int64)

    endpoint_ids = (
        np.unique(np.concatenate([raw_src, raw_dst]))
        if raw_rows
        else np.empty(0, dtype=np.int64)
    )
    missing_endpoints = (
        np.setdiff1d(endpoint_ids, vertex_ids, assume_unique=True)
        if len(endpoint_ids)
        else np.empty(0, dtype=np.int64)
    )
    if len(vertex_ids) or len(endpoint_ids):
        nodes = np.unique(np.concatenate([vertex_ids, endpoint_ids]))
    else:
        nodes = np.empty(0, dtype=np.int64)
    if len(nodes) == 0:
        raise ValueError(f"输入图没有节点：{tag}")

    self_loops_removed = int(np.count_nonzero(raw_src == raw_dst)) if raw_rows else 0
    nonself_mask = raw_src != raw_dst
    src = raw_src[nonself_mask]
    dst = raw_dst[nonself_mask]

    if view == GRAPH_VIEW_DIRECTED:
        pairs = np.column_stack([src, dst]) if len(src) else np.empty((0, 2), dtype=np.int64)
        unique_pairs = np.unique(pairs, axis=0) if len(pairs) else np.empty((0, 2), dtype=np.int64)
        duplicate_edges_removed = int(len(pairs) - len(unique_pairs))
        directed = True
        graph_type = GRAPH_VIEW_DIRECTED
    else:
        low = np.minimum(src, dst)
        high = np.maximum(src, dst)
        pairs = np.column_stack([low, high]) if len(low) else np.empty((0, 2), dtype=np.int64)
        unique_pairs = np.unique(pairs, axis=0) if len(pairs) else np.empty((0, 2), dtype=np.int64)
        duplicate_edges_removed = int(len(pairs) - len(unique_pairs))
        directed = False
        graph_type = GRAPH_VIEW_UNDIRECTED_PROJECTION

    if len(unique_pairs):
        edges = (
            pd.DataFrame(unique_pairs, columns=["src", "dst"])
            .astype({"src": "int64", "dst": "int64"})
            .sort_values(["src", "dst"])
            .reset_index(drop=True)
        )
    else:
        edges = pd.DataFrame(
            {"src": pd.Series(dtype="int64"), "dst": pd.Series(dtype="int64")}
        )

    input_paths = [_logical_parquet_path(parquet_root, edges_dir)]
    if vertices_dir.is_dir():
        input_paths.append(_logical_parquet_path(parquet_root, vertices_dir))
    info = {
        "tag": tag,
        "dataset": tag.split("_", 1)[0],
        "view": view,
        "directed": bool(directed),
        "graph_type": graph_type,
        "vertices": int(len(nodes)),
        "input_edge_rows": raw_rows,
        "self_loops_removed": self_loops_removed,
        "duplicate_edges_removed": duplicate_edges_removed,
        "edges": int(len(unique_pairs)),
        "missing_endpoint_nodes_added": int(len(missing_endpoints)),
        "input_paths": input_paths,
    }
    return GraphInput(
        tag=tag,
        dataset=tag.split("_", 1)[0],
        view=view,
        directed=bool(directed),
        nodes=nodes,
        edges=edges,
        input_info=info,
    )


def load_directed_graph(
    tag: str,
    *,
    parquet_root: str | Path = PARQUET_ROOT,
) -> GraphInput:
    return load_graph(tag, view=GRAPH_VIEW_DIRECTED, parquet_root=parquet_root)


def load_undirected_projection(
    tag: str,
    *,
    parquet_root: str | Path = PARQUET_ROOT,
) -> GraphInput:
    return load_graph(tag, view=GRAPH_VIEW_UNDIRECTED_PROJECTION, parquet_root=parquet_root)


def results_dir(module: str, root: Path = RESULTS_ROOT) -> Path:
    _validate_module(module)
    return Path(root) / module


def assignments_dir(
    tag: str,
    name: str,
    root: Path = DERIVED_PARQUET_ROOT,
) -> Path:
    """Return the write location for derived node-level assignments."""
    return Path(root) / str(tag) / "ads" / str(name)


def _validate_module(module: str) -> None:
    if module not in MODULE_IDS:
        raise ValueError(f"未知网络实验模块：{module}")


def _assert_finite_json(payload: Any) -> None:
    try:
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("结果包含不可序列化值或 NaN/Infinity") from exc


def _schema_errors(payload: Mapping[str, Any]) -> list[str]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    return [
        f"{'.'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
        for error in sorted(
            validator.iter_errors(payload),
            key=lambda item: list(item.path),
        )
    ]


def validate_result_envelope(payload: Mapping[str, Any]) -> None:
    _assert_finite_json(payload)
    errors = _schema_errors(payload)
    if errors:
        raise ValueError("结果不符合统一契约：" + "；".join(errors[:5]))


def _atomic_write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return path


def write_json_file(path: Path, payload: Mapping[str, Any]) -> Path:
    _assert_finite_json(payload)
    text = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    ) + "\n"
    return _atomic_write_text(Path(path), text)


def write_csv_file(path: Path, frame: pd.DataFrame) -> Path:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("write_csv_file 只接受 pandas.DataFrame")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)
    return path


def write_parquet_part(directory: Path, frame: pd.DataFrame) -> Path:
    """Write one deterministic Parquet part; existing other parts are preserved."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("write_parquet_part 只接受 pandas.DataFrame")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    part = directory / "part-00000.parquet"
    temporary = directory / ".part-00000.parquet.tmp"
    frame.to_parquet(temporary, index=False)
    temporary.replace(part)
    return part


def build_result_envelope(
    *,
    module: str,
    scope: ModuleScope,
    parameters: Mapping[str, Any],
    input_info: Mapping[str, Any],
    result: Mapping[str, Any],
    limitations: list[str],
    script: str,
    status: str = "success",
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    _validate_module(module)
    generated = generated_at_utc or datetime.now(timezone.utc).replace(
        microsecond=0
    ).isoformat()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": module,
        "dataset": scope.dataset,
        "tag": scope.tag,
        "scope": {
            "graph_scope": scope.graph_scope,
            "graph_type": scope.graph_type,
            "sample_frac": scope.sample_frac,
            "sample_mode": scope.sample_mode,
        },
        "status": status,
        "parameters": dict(parameters),
        "input": dict(input_info),
        "provenance": {
            "script": Path(script).as_posix(),
            "generated_at_utc": generated,
            "python_version": platform.python_version(),
        },
        "result": dict(result),
        "limitations": list(limitations),
    }
    validate_result_envelope(payload)
    return payload


def write_module_summary(
    *,
    module: str,
    tag: str,
    scope: ModuleScope,
    parameters: Mapping[str, Any],
    input_info: Mapping[str, Any],
    result: Mapping[str, Any],
    limitations: list[str],
    script: str,
    root: Path = RESULTS_ROOT,
    status: str = "success",
    generated_at_utc: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    payload = build_result_envelope(
        module=module,
        scope=scope,
        parameters=parameters,
        input_info=input_info,
        result=result,
        limitations=limitations,
        script=script,
        status=status,
        generated_at_utc=generated_at_utc,
    )
    path = results_dir(module, root) / f"{tag}_summary.json"
    return write_json_file(path, payload), payload


def load_module_summary(
    *,
    module: str,
    tag: str,
    root: Path = RESULTS_ROOT,
) -> dict[str, Any] | None:
    _validate_module(module)
    path = results_dir(module, root) / f"{tag}_summary.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            return None
        validate_result_envelope(payload)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ):
        return None
    return payload if payload.get("module") == module and payload.get("tag") == tag else None


def scope_label(scope: Mapping[str, Any]) -> str:
    graph_scope = scope.get("graph_scope")
    tag = scope.get("tag", "")
    if graph_scope == "full":
        return f"全量（{tag}）"
    fraction = scope.get("sample_frac")
    if fraction is None:
        return f"抽样（{tag}）"
    mode = scope.get("sample_mode")
    unit = "边抽样" if mode == "edge" else "抽样"
    return f"{float(fraction):.0%} {unit}（{tag}）"
