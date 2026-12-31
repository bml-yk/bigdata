# -*- coding: utf-8 -*-
"""Validate versioned result envelopes for network experiment modules."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab.framework import (  # noqa: E402
    MODULE_IDS,
    RESULTS_ROOT,
    validate_result_envelope,
)


BOWTIE_REGIONS = {
    "in",
    "core",
    "out",
    "tubes",
    "tendrils",
    "disconnected",
}


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_bowtie_result(payload: dict, results_root: Path) -> list[str]:
    errors: list[str] = []
    result = payload.get("result") or {}
    regions = result.get("regions")
    flows = result.get("flows")
    checks = result.get("checks") or {}
    input_info = payload.get("input") or {}
    main_scc = result.get("main_scc") or {}

    if not isinstance(regions, list) or len(regions) != 6:
        errors.append("bowtie: regions 必须是 6 个区域")
        return errors
    region_ids = [item.get("region") for item in regions]
    if set(region_ids) != BOWTIE_REGIONS or len(region_ids) != len(set(region_ids)):
        errors.append("bowtie: 区域标识缺失、重复或不属于六类标准区域")

    try:
        region_sum = sum(int(item.get("node_count")) for item in regions)
        vertices = int(input_info.get("vertices"))
    except (TypeError, ValueError):
        errors.append("bowtie: 节点数或输入顶点数不是整数")
    else:
        if region_sum != vertices:
            errors.append(f"bowtie: 六区域节点数之和 {region_sum} != 输入 {vertices}")
        if checks.get("partition_node_sum") != region_sum:
            errors.append("bowtie: checks.partition_node_sum 与区域表不一致")
        if checks.get("matches_input_nodes") is not True:
            errors.append("bowtie: matches_input_nodes 不是 true")

    core = next((item for item in regions if item.get("region") == "core"), {})
    if core.get("node_count") != main_scc.get("node_count"):
        errors.append("bowtie: 主 SCC 节点数与 core 区域不一致")

    if not isinstance(flows, list) or len(flows) != 36:
        errors.append("bowtie: flows 必须包含 6 × 6 个有向组合")
    else:
        pairs = {
            (item.get("source_region"), item.get("target_region"))
            for item in flows
        }
        expected_pairs = {
            (source, target)
            for source in BOWTIE_REGIONS
            for target in BOWTIE_REGIONS
        }
        if pairs != expected_pairs or len(flows) != len(pairs):
            errors.append("bowtie: flows 组合缺失或重复")
        try:
            flow_sum = sum(int(item.get("edge_count")) for item in flows)
            directed_edges = int(result.get("directed_edges"))
        except (TypeError, ValueError):
            errors.append("bowtie: 流向边数不是整数")
        else:
            if flow_sum != directed_edges:
                errors.append(
                    f"bowtie: 流向矩阵合计 {flow_sum} != 有向边 {directed_edges}"
                )

    reciprocity = result.get("global_reciprocity_rate")
    if not _finite_number(reciprocity) or not 0 <= float(reciprocity) <= 1:
        errors.append("bowtie: global_reciprocity_rate 必须在 [0, 1]")

    for name in ("regions", "flows", "top_sccs"):
        relative = (result.get("files") or {}).get(name)
        if not isinstance(relative, str) or not relative:
            errors.append(f"bowtie: files.{name} 缺失")
            continue
        if relative.startswith("/") or ".." in Path(relative).parts:
            errors.append(f"bowtie: files.{name} 不是安全的相对路径")
            continue
        if not (Path(results_root).parent / relative).is_file():
            errors.append(f"bowtie: 结果文件不存在：{relative}")
    return errors


MODULE_VALIDATORS = {
    "bowtie": validate_bowtie_result,
}


def validate_results(root: Path = RESULTS_ROOT) -> tuple[list[str], list[dict]]:
    root = Path(root)
    errors: list[str] = []
    payloads: list[dict] = []
    for module in MODULE_IDS:
        module_dir = root / module
        if not module_dir.is_dir():
            continue
        for path in sorted(module_dir.glob("*_summary.json")):
            label = path.relative_to(root).as_posix()
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{label}: 无法读取：{exc}")
                continue
            try:
                validate_result_envelope(payload)
            except ValueError as exc:
                errors.append(f"{label}: {exc}")
                continue
            expected_tag = path.name[: -len("_summary.json")]
            if payload.get("module") != module:
                errors.append(f"{label}: module={payload.get('module')} 与目录不一致")
            if payload.get("tag") != expected_tag:
                errors.append(f"{label}: tag={payload.get('tag')} 与文件名不一致")
            validator = MODULE_VALIDATORS.get(module)
            if validator:
                errors.extend(f"{label}: {item}" for item in validator(payload, root))
            payloads.append(payload)
    if not payloads:
        errors.append(f"{root}: 没有找到任何网络实验汇总结果")
    return errors, payloads


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验网络实验模块统一结果")
    parser.add_argument("--root", type=Path, default=RESULTS_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors, payloads = validate_results(args.root)
    if errors:
        for error in errors:
            print("FAIL", error)
        raise SystemExit(1)
    for payload in payloads:
        print(f"PASS {payload['module']} {payload['tag']} schema={payload['schema_version']}")
    print(f"网络实验结果校验通过：{len(payloads)} 项")


if __name__ == "__main__":
    main()
