# -*- coding: utf-8 -*-
"""连通性任务验收：手工小图 + 正式结果求和一致性。"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

EDGES = [
    (0, 1),
    (1, 2),
    (2, 0),
    (2, 3),
    (3, 4),
    (4, 3),
]

EXPECTED = {
    "out_degree": {0: 1, 1: 1, 2: 2, 3: 1, 4: 1},
    "in_degree": {0: 1, 1: 1, 2: 1, 3: 2, 4: 1},
    "weak": [[0, 1, 2, 3, 4]],
    "strong": [[0, 1, 2], [3, 4]],
    "core_1": [0, 1, 2, 3, 4],
    "core_2": [0, 1, 2],
    "max_core": 2,
}


def normalized(parts):
    return sorted((sorted(part) for part in parts), key=lambda part: (len(part), part))


def kcore_level_map(rows):
    """把 k-core CSV 转成 {core: node_count}，并检查 core 层级是否重复。"""
    levels = {}
    duplicate = False
    for row in rows:
        core = int(row["core"])
        count = int(row["node_count"])
        if core in levels:
            duplicate = True
        levels[core] = count
    return levels, duplicate


def compare_kcore_artifacts(summary, csv_rows, kcore_summary, csv_exists, json_exists):
    """强制比较 components 内嵌结果、k-core CSV 和独立 k-core JSON。

    只有 components_summary 明确声明该数据集跳过 k-core（kcore=None）时，
    才不要求 CSV/JSON。只要声明了 k-core，任一必交文件缺失或数字不一致都 FAIL。
    """
    checks = {}
    details = {"required": False}
    nested = summary.get("kcore")
    if nested is None:
        return checks, details

    details["required"] = True
    tag_nodes = int(summary["nodes"])
    checks["kcore_csv_exists"] = bool(csv_exists)
    checks["kcore_summary_json_exists"] = bool(json_exists)

    if not csv_exists or not json_exists:
        details["missing_artifacts"] = {
            "csv": not csv_exists,
            "summary_json": not json_exists,
        }
        return checks, details

    csv_levels, duplicate_level = kcore_level_map(csv_rows)
    json_levels = {
        int(item["core"]): int(item["node_count"])
        for item in (kcore_summary or {}).get("level_counts", [])
    }
    nested_levels = {
        int(item["core"]): int(item["node_count"])
        for item in nested.get("level_counts", [])
    }

    csv_sum = sum(csv_levels.values())
    max_core = max(csv_levels) if csv_levels else 0
    max_core_nodes = csv_levels.get(max_core, 0)
    expected_ratio = round(max_core_nodes / tag_nodes, 6) if tag_nodes else None
    undirected_edges = summary.get("undirected_projection_edges")

    checks.update({
        "kcore_csv_levels_unique": not duplicate_level,
        "kcore_csv_sum": csv_sum == tag_nodes,
        "kcore_reported_sum": nested.get("core_number_sum_matches_nodes") is True,
        "kcore_max_matches_csv": int(nested.get("max_core", -1)) == max_core,
        "kcore_max_nodes_match": int(nested.get("max_core_nodes", -1)) == max_core_nodes,
        "kcore_ratio_match": nested.get("max_core_ratio") == expected_ratio,
        "kcore_json_nodes": int(kcore_summary.get("nodes", -1)) == tag_nodes,
        "kcore_json_sum": sum(json_levels.values()) == tag_nodes,
        "kcore_json_max": int(kcore_summary.get("max_core", -1)) == max_core,
        "kcore_json_max_nodes": int(kcore_summary.get("max_core_nodes", -1)) == max_core_nodes,
        "kcore_json_ratio": kcore_summary.get("max_core_ratio") == expected_ratio,
        "kcore_levels_match_csv": csv_levels == json_levels,
        "kcore_components_levels_match_csv": csv_levels == nested_levels,
        "kcore_undirected_edges_match": (
            undirected_edges is not None
            and int(kcore_summary.get("undirected_edges", -1)) == int(undirected_edges)
            and int(nested.get("undirected_edges", -1)) == int(undirected_edges)
        ),
    })
    details.update({
        "nodes": tag_nodes,
        "csv_sum": csv_sum,
        "max_core": max_core,
        "max_core_nodes": max_core_nodes,
        "csv_levels": csv_levels,
        "json_levels": json_levels,
        "components_levels": nested_levels,
        "undirected_edges": undirected_edges,
    })
    return checks, details


def validate_small_graph():
    directed = nx.DiGraph()
    directed.add_edges_from(EDGES)
    undirected = nx.Graph()
    undirected.add_edges_from(EDGES)

    out_degree = dict(sorted(directed.out_degree()))
    in_degree = dict(sorted(directed.in_degree()))
    weak = normalized(nx.weakly_connected_components(directed))
    strong = normalized(nx.strongly_connected_components(directed))
    core_number = nx.core_number(undirected)
    core_counts = Counter(core_number.values())
    core_1 = sorted(node for node, core in core_number.items() if core >= 1)
    core_2 = sorted(node for node, core in core_number.items() if core >= 2)
    max_core = max(core_number.values()) if core_number else 0

    actual = {
        "edges": len(EDGES),
        "nodes": sorted(directed.nodes()),
        "out_degree": out_degree,
        "in_degree": in_degree,
        "weak": weak,
        "strong": strong,
        "core_number": dict(sorted(core_number.items())),
        "core_1": core_1,
        "core_2": core_2,
        "max_core": max_core,
    }
    checks = {
        "out_degree": out_degree == EXPECTED["out_degree"],
        "in_degree": in_degree == EXPECTED["in_degree"],
        "weak_components": weak == normalized(EXPECTED["weak"]),
        "strong_components": strong == normalized(EXPECTED["strong"]),
        "core_1": core_1 == EXPECTED["core_1"],
        "core_2": core_2 == EXPECTED["core_2"],
        "max_core": max_core == EXPECTED["max_core"],
        "weak_size_sum": sum(len(part) for part in weak) == directed.number_of_nodes(),
        "strong_size_sum": sum(len(part) for part in strong) == directed.number_of_nodes(),
        "core_number_sum": sum(core_counts.values()) == undirected.number_of_nodes(),
    }
    return checks, {"expected": EXPECTED, "actual": actual}


def validate_result(tag):
    summary_path = RESULTS / f"{tag}_components_summary.json"
    sizes_path = RESULTS / f"{tag}_components_sizes.csv"
    if not summary_path.exists() or not sizes_path.exists():
        return {f"{tag}_files_exist": False}, {"missing": [str(summary_path), str(sizes_path)]}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with open(sizes_path, "r", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    node_sums = {}
    component_counts = {}
    for row in rows:
        kind = row["kind"]
        node_sums[kind] = node_sums.get(kind, 0) + int(row["node_count"])
        component_counts[kind] = component_counts.get(kind, 0) + int(row["component_count"])

    checks = {
        f"{tag}_files_exist": True,
        f"{tag}_weak_sum": node_sums.get("weak") == summary["nodes"],
        f"{tag}_weak_count": component_counts.get("weak") == summary["weak"]["count"],
        f"{tag}_weak_reported_sum": summary["weak"]["size_sum_matches_nodes"],
    }
    if summary["strong"]:
        checks[f"{tag}_strong_sum"] = node_sums.get("strong") == summary["nodes"]
        checks[f"{tag}_strong_count"] = component_counts.get("strong") == summary["strong"]["count"]
        checks[f"{tag}_strong_reported_sum"] = summary["strong"]["size_sum_matches_nodes"]

    kcore_path = RESULTS / f"{tag}_kcore_sizes.csv"
    kcore_summary_path = RESULTS / f"{tag}_kcore_summary.json"
    kcore_details = {"required": summary.get("kcore") is not None}
    if summary.get("kcore") is not None:
        kcore_csv_exists = kcore_path.is_file()
        kcore_json_exists = kcore_summary_path.is_file()
        kcore_rows = []
        kcore_summary = None

        if kcore_csv_exists:
            with open(kcore_path, "r", encoding="utf-8-sig") as handle:
                kcore_rows = list(csv.DictReader(handle))

        if kcore_json_exists:
            try:
                kcore_summary = json.loads(kcore_summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                # 文件存在但 JSON 损坏时也必须 FAIL，不能按“缺少文件”静默跳过。
                kcore_json_exists = False

        kcore_checks, kcore_details = compare_kcore_artifacts(
            summary=summary,
            csv_rows=kcore_rows,
            kcore_summary=kcore_summary,
            csv_exists=kcore_csv_exists,
            json_exists=kcore_json_exists,
        )
        for name, passed in kcore_checks.items():
            checks[f"{tag}_{name}"] = passed

    if tag == "facebook":
        checks[f"{tag}_strong_skipped_as_undirected"] = summary.get("strong") is None

    details = {
        "nodes": summary["nodes"],
        "scope": summary["scope"],
        "component_node_sums": node_sums,
        "component_counts": component_counts,
        "max_core": summary["kcore"]["max_core"] if summary["kcore"] else None,
        "kcore": kcore_details,
    }
    return checks, details


def main():
    small_checks, small_details = validate_small_graph()
    dataset_checks = {}
    dataset_details = {}
    for tag in ("facebook", "livejournal_e1", "livejournal"):
        checks, details = validate_result(tag)
        dataset_checks.update(checks)
        dataset_details[tag] = details

    all_checks = {**small_checks, **dataset_checks}
    payload = {
        "all_passed": all(all_checks.values()),
        "small_graph": {"checks": small_checks, **small_details},
        "datasets": {"checks": dataset_checks, "details": dataset_details},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "connectivity_validation.json"
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print("手工小图：")
    for name, passed in small_checks.items():
        print(("PASS" if passed else "FAIL"), name)
    print("正式结果：")
    for name, passed in dataset_checks.items():
        print(("PASS" if passed else "FAIL"), name)
    print("全部通过:", payload["all_passed"])
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
