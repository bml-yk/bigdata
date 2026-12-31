# -*- coding: utf-8 -*-
"""Build small, view-scoped node-profile overlay JSON files.

The script reads already-produced node-level Parquet assignments and exports
only nodes present in an existing A graph view. It never recomputes graph
algorithms and never copies full node tables into results/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import dashboard_graph as graph  # noqa: E402
from src.node_profile import BOWTIE_LABELS, view_nodes_sha256  # noqa: E402


DEFAULT_PARQUET_ROOT = PROJECT_ROOT / "data" / "parquet"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_OUTPUT_ROOT = DEFAULT_RESULTS_ROOT / "node_profiles"


def _stable_id(value):
    if value is None or isinstance(value, bool):
        raise ValueError("节点标识不能是空值或布尔值")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if not text:
        raise ValueError("节点标识不能为空")
    return text


def _view_source_ids(view):
    return {
        _stable_id(node.get("source_id", node.get("id")))
        for node in (view.get("nodes") or [])
        if isinstance(node, dict) and node.get("id") is not None
    }


def _parquet_files(path):
    path = Path(path)
    if not path.exists():
        return []
    return sorted(item for item in path.glob("*.parquet") if item.is_file())


def _read_rows(path, columns):
    path = Path(path)
    files = _parquet_files(path)
    if not files:
        return None
    try:
        table = pq.read_table(str(path), columns=list(columns))
    except Exception as exc:
        raise ValueError(f"无法读取 Parquet {path.name}：{type(exc).__name__}: {exc}") from exc
    return table.to_pylist()


def _logical_core_path(tag):
    return f"data/parquet/{tag}/ads/core_assignments"


def _read_core(parquet_root, tag, allowed):
    path = Path(parquet_root) / tag / "ads" / "core_assignments"
    rows = _read_rows(path, ["node_id", "core_number"])
    if rows is None:
        return {}, None
    values = {}
    for row in rows:
        source_id = _stable_id(row["node_id"])
        if source_id not in allowed:
            continue
        value = row["core_number"]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(f"core_assignments 中 {source_id} 的 core_number 非法")
        if source_id in values:
            raise ValueError(f"core_assignments 含重复节点 {source_id}")
        values[source_id] = value
    logical = _logical_core_path(tag)
    return values, logical if values else None


def _read_facebook_ego_louvain(parquet_root, allowed, ego):
    path = (
        Path(parquet_root)
        / "facebook"
        / "ads"
        / "community_assignments"
        / "algorithm=louvain_ego"
    )
    rows = _read_rows(path, ["ego", "node_id", "group_id"])
    if rows is None:
        return {}, None
    values = {}
    for row in rows:
        row_ego = row.get("ego")
        if isinstance(row_ego, bool) or not isinstance(row_ego, int):
            raise ValueError("louvain_ego 的 ego 列必须是整数")
        if row_ego != ego:
            continue
        source_id = _stable_id(row["node_id"])
        if source_id not in allowed:
            continue
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"louvain_ego 中 {source_id} 的 group_id 非法")
        if source_id in values:
            raise ValueError(
                f"louvain_ego ego={ego} 含重复节点 {source_id}"
            )
        values[source_id] = group_id
    logical = "data/parquet/facebook/ads/community_assignments/algorithm=louvain_ego"
    return values, logical if values else None


def _read_membership_table(parquet_root, tag, algorithm, allowed):
    path = (
        Path(parquet_root)
        / tag
        / "ads"
        / "community_assignments"
        / ("algorithm=" + algorithm)
    )
    rows = _read_rows(path, ["node_id", "group_id"])
    if rows is None:
        return {}, None
    values = {}
    for row in rows:
        source_id = _stable_id(row["node_id"])
        if source_id not in allowed:
            continue
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"{algorithm} 中 {source_id} 的 group_id 非法")
        if source_id in values:
            raise ValueError(f"{algorithm} 含重复节点 {source_id}")
        values[source_id] = group_id
    logical = (
        f"data/parquet/{tag}/ads/community_assignments/algorithm={algorithm}"
    )
    return values, logical if values else None


def _read_bowtie(parquet_root, tag, allowed):
    path = (
        Path(parquet_root)
        / "_derived"
        / tag
        / "ads"
        / "bowtie_assignments"
    )
    rows = _read_rows(path, ["node_id", "region"])
    if rows is None:
        return {}, None
    values = {}
    for row in rows:
        source_id = _stable_id(row["node_id"])
        if source_id not in allowed:
            continue
        region = row.get("region")
        if not isinstance(region, str) or region.lower() not in BOWTIE_LABELS:
            raise ValueError(f"bowtie_assignments 中 {source_id} 的 region 非法")
        if source_id in values:
            raise ValueError(f"bowtie_assignments 含重复节点 {source_id}")
        values[source_id] = region.lower()
    logical = f"data/parquet/_derived/{tag}/ads/bowtie_assignments"
    return values, logical if values else None


def _set_node(nodes, source_id):
    return nodes.setdefault(str(source_id), {})


def build_view_overlay(dataset, view, parquet_root):
    """Return one validated overlay payload, or None when no source exists."""
    tag = str((view.get("scope") or {}).get("tag", ""))
    if not tag:
        raise ValueError("图视图缺少 scope.tag")
    allowed = _view_source_ids(view)
    if not allowed:
        raise ValueError("图视图没有节点")
    nodes = {}
    inputs = []

    core, core_source = _read_core(parquet_root, tag, allowed)
    if core_source:
        inputs.append(core_source)
        for source_id, value in sorted(core.items()):
            _set_node(nodes, source_id)["core_number"] = {
                "value": int(value),
                "scope": "undirected_projection",
                "source": core_source,
            }

    if dataset == "facebook":
        ego = (view.get("scope") or {}).get("ego")
        if isinstance(ego, int) and not isinstance(ego, bool) and ego >= 0:
            louvain, louvain_source = _read_facebook_ego_louvain(
                parquet_root, allowed, ego
            )
            if louvain_source:
                inputs.append(louvain_source)
                for source_id, group_id in sorted(louvain.items()):
                    membership = _set_node(nodes, source_id).setdefault(
                        "memberships", {}
                    )
                    membership["louvain_ego"] = {
                        "value": group_id,
                        "algorithm": "louvain_ego",
                        "tag": "facebook",
                        "ego": ego,
                        "source": louvain_source,
                    }

    if dataset == "livejournal" and tag == "livejournal_e1":
        lpa, lpa_source = _read_membership_table(
            parquet_root, tag, "lpa", allowed
        )
        if lpa_source:
            inputs.append(lpa_source)
            for source_id, group_id in sorted(lpa.items()):
                membership = _set_node(nodes, source_id).setdefault(
                    "memberships", {}
                )
                membership["lpa"] = {
                    "value": group_id,
                    "algorithm": "lpa",
                    "tag": tag,
                    "source": lpa_source,
                }
        bowtie, bowtie_source = _read_bowtie(parquet_root, tag, allowed)
        if bowtie_source:
            inputs.append(bowtie_source)
            for source_id, region in sorted(bowtie.items()):
                _set_node(nodes, source_id)["bowtie_region"] = {
                    "value": region,
                    "label": BOWTIE_LABELS[region],
                    "tag": tag,
                    "source": bowtie_source,
                }

    if not nodes:
        return None
    return {
        "schema_version": "1.0",
        "module": "node_profile_overlay",
        "dataset": dataset,
        "tag": tag,
        "view_id": view.get("view_id"),
        "view_nodes_sha256": view_nodes_sha256(view),
        "view_scope": view.get("scope") or {},
        "provenance": {
            "script": "src/build_node_profile_overlays.py",
            "inputs": sorted(inputs),
        },
        "nodes": {source_id: nodes[source_id] for source_id in sorted(nodes)},
    }


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    path.write_text(text + "\n", encoding="utf-8")


def iter_dataset_views(results_root, dataset):
    manifest = graph.load_manifest(Path(results_root) / "graph_views", dataset)
    if manifest is None:
        raise FileNotFoundError(f"缺少可读的 {dataset} 图视图 manifest")
    for entry in manifest.get("views") or []:
        view = graph.load_view(
            Path(results_root) / "graph_views", dataset, entry
        )
        if view is None:
            raise ValueError(f"{dataset} 图视图条目不可读：{entry.get('id')}")
        yield entry, view


def build_overlays_for_dataset(
    dataset,
    *,
    parquet_root=DEFAULT_PARQUET_ROOT,
    results_root=DEFAULT_RESULTS_ROOT,
    output_root=DEFAULT_OUTPUT_ROOT,
):
    """Build every eligible overlay for one dataset and return a summary."""
    summaries = []
    for entry, view in iter_dataset_views(results_root, dataset):
        payload = build_view_overlay(dataset, view, parquet_root)
        output_path = (
            Path(output_root)
            / str((view.get("scope") or {}).get("tag"))
            / f"{view.get('view_id')}.json"
        )
        if payload is None:
            summaries.append({
                "dataset": dataset,
                "view_id": view.get("view_id"),
                "status": "skipped_missing_inputs",
                "output": None,
                "nodes": 0,
            })
            continue
        _write_json(output_path, payload)
        summaries.append({
            "dataset": dataset,
            "view_id": entry.get("id", view.get("view_id")),
            "status": "written",
            "output": output_path.as_posix(),
            "nodes": len(payload["nodes"]),
            "inputs": payload["provenance"]["inputs"],
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(
        description="从已有节点级 Parquet 生成当前图视图的节点档案补全 JSON"
    )
    parser.add_argument(
        "--dataset",
        choices=["facebook", "livejournal", "all"],
        default="all",
    )
    parser.add_argument("--data-root", default=str(DEFAULT_PARQUET_ROOT))
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    args = parser.parse_args()

    datasets = (
        ["facebook", "livejournal"]
        if args.dataset == "all"
        else [args.dataset]
    )
    summaries = []
    for dataset in datasets:
        summaries.extend(
            build_overlays_for_dataset(
                dataset,
                parquet_root=Path(args.data_root),
                results_root=Path(args.results_root),
                output_root=Path(args.output_root),
            )
        )
    for item in summaries:
        if item["status"] == "written":
            print(
                "  已写出 %s（%d 个视图节点）"
                % (item["output"], item["nodes"])
            )
        else:
            print(
                "  跳过 %s/%s：缺少节点级派生输入"
                % (item["dataset"], item["view_id"])
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
