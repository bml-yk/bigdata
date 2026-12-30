# -*- coding: utf-8 -*-
"""Validate manifest/view JSON against the public graph-view 1.0 contract."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import PROJECT_ROOT, RESULTS


SCHEMA_DIR = PROJECT_ROOT / "contracts"


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _schema_errors(instance: dict, schema: dict, prefix: str) -> list[str]:
    validator = Draft202012Validator(schema)
    errors = []
    for error in sorted(validator.iter_errors(instance), key=lambda item: list(item.path)):
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        errors.append(f"{prefix}: {location}: {error.message}")
    return errors


def _finite_coordinates(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_view(view: dict, schema: dict, dataset: str, label: str) -> list[str]:
    errors = _schema_errors(view, schema, label)
    if errors:
        return errors
    if view["dataset"] != dataset:
        errors.append(f"{label}: dataset={view['dataset']} 与 manifest 的 {dataset} 不一致")

    nodes = view["nodes"]
    edges = view["edges"]
    node_ids = [node["id"] for node in nodes]
    duplicates = sorted(node_id for node_id, count in Counter(node_ids).items() if count > 1)
    if duplicates:
        errors.append(f"{label}: 节点 ID 重复：{duplicates[:5]}")
    if view["view_summary"] != {"nodes": len(nodes), "edges": len(edges)}:
        errors.append(f"{label}: view_summary 与实际节点/边数不一致")

    node_set = set(node_ids)
    seen_edges = set()
    for index, edge in enumerate(edges):
        source, target = edge["source"], edge["target"]
        if source not in node_set or target not in node_set:
            errors.append(f"{label}: 第 {index} 条边引用不存在的节点")
        if source == target:
            errors.append(f"{label}: 第 {index} 条边是自环")
        if view["directed"]:
            key = (source, target)
        else:
            key = tuple(sorted((source, target)))
        if key in seen_edges:
            errors.append(f"{label}: 第 {index} 条边重复：{key}")
        seen_edges.add(key)

    groupings = {item["id"]: item for item in view["groupings"]}
    memberships_seen: dict[str, Counter] = {
        grouping_id: Counter() for grouping_id in groupings
    }
    for node in nodes:
        if not _finite_coordinates(node["x"]) or not _finite_coordinates(node["y"]):
            errors.append(f"{label}: 节点 {node['id']} 坐标不是有限数值")
        for grouping_id, membership in node["memberships"].items():
            grouping = groupings.get(grouping_id)
            if grouping is None:
                errors.append(
                    f"{label}: 节点 {node['id']} 使用未声明的 grouping={grouping_id}"
                )
                continue
            values = membership if isinstance(membership, list) else [membership]
            if grouping["kind"] == "partition" and isinstance(membership, list):
                errors.append(
                    f"{label}: partition grouping={grouping_id} 不允许数组归属"
                )
            known_groups = {group["id"] for group in grouping["groups"]}
            for group_id in values:
                if group_id not in known_groups:
                    errors.append(
                        f"{label}: 节点 {node['id']} 引用未知 group={group_id}"
                    )
                else:
                    memberships_seen[grouping_id][group_id] += 1

    for grouping_id, grouping in groupings.items():
        group_ids = [group["id"] for group in grouping["groups"]]
        duplicate_groups = [
            group_id
            for group_id, count in Counter(group_ids).items()
            if count > 1
        ]
        if duplicate_groups:
            errors.append(f"{label}: grouping={grouping_id} 存在重复组：{duplicate_groups}")
        for group in grouping["groups"]:
            actual = memberships_seen[grouping_id][group["id"]]
            if group["size"] != actual:
                errors.append(
                    f"{label}: grouping={grouping_id} group={group['id']} "
                    f"声明 size={group['size']}，实际覆盖 {actual} 个节点"
                )
    return errors


def validate_tree(root: Path, schema_dir: Path = SCHEMA_DIR) -> list[str]:
    root = root.resolve()
    manifest_schema = _load_json(schema_dir / "graph-manifest-v1.schema.json")
    view_schema = _load_json(schema_dir / "graph-view-v1.schema.json")
    errors: list[str] = []
    manifest_paths = sorted(root.glob("*/manifest.json"))
    if not manifest_paths:
        return [f"{root}: 没有找到任何 */manifest.json"]

    for manifest_path in manifest_paths:
        dataset_dir = manifest_path.parent
        label = manifest_path.relative_to(root).as_posix()
        try:
            manifest = _load_json(manifest_path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{label}: 无法读取：{exc}")
            continue
        manifest_errors = _schema_errors(manifest, manifest_schema, label)
        errors.extend(manifest_errors)
        if manifest_errors:
            continue
        dataset = manifest["dataset"]
        view_ids = [entry["id"] for entry in manifest["views"]]
        if len(view_ids) != len(set(view_ids)):
            errors.append(f"{label}: views.id 重复")
        if manifest["default_view"] not in view_ids:
            errors.append(f"{label}: default_view 不在 views 中")

        for entry in manifest["views"]:
            relative = entry["path"]
            view_path = (dataset_dir / relative).resolve()
            try:
                view_path.relative_to(dataset_dir.resolve())
            except ValueError:
                errors.append(f"{label}: 视图路径越出数据集目录：{relative}")
                continue
            if not view_path.is_file():
                errors.append(f"{label}: 登记的视图不存在：{relative}")
                continue
            view_label = f"{dataset_dir.name}/{relative}"
            try:
                view = _load_json(view_path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{view_label}: 无法读取：{exc}")
                continue
            view_errors = validate_view(view, view_schema, dataset, view_label)
            errors.extend(view_errors)
            if view_errors:
                continue
            if view["view_id"] != entry["id"]:
                errors.append(f"{view_label}: view_id 与 manifest id 不一致")
            if view["view_kind"] != entry["view_kind"]:
                errors.append(f"{view_label}: view_kind 与 manifest 不一致")
            if view["view_summary"]["nodes"] != entry["nodes"]:
                errors.append(f"{view_label}: 节点数与 manifest 不一致")
            if view["view_summary"]["edges"] != entry["edges"]:
                errors.append(f"{view_label}: 边数与 manifest 不一致")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验 graph v1 视图与 manifest")
    parser.add_argument("--root", type=Path, default=RESULTS / "graph_views")
    parser.add_argument("--schemas", type=Path, default=SCHEMA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors = validate_tree(args.root, args.schemas)
    if errors:
        for error in errors:
            print("FAIL", error)
        raise SystemExit(1)
    manifests = sorted(args.root.resolve().glob("*/manifest.json"))
    for manifest_path in manifests:
        payload = _load_json(manifest_path)
        print(
            "PASS %-12s %d 个视图（默认 %s）"
            % (
                payload["dataset"],
                len(payload["views"]),
                payload["default_view"],
            )
        )
    print("图视图契约校验通过")


if __name__ == "__main__":
    main()
