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
    if summary["kcore"] and kcore_path.exists():
        with open(kcore_path, "r", encoding="utf-8-sig") as handle:
            kcore_rows = list(csv.DictReader(handle))
        kcore_sum = sum(int(row["node_count"]) for row in kcore_rows)
        checks[f"{tag}_kcore_sum"] = kcore_sum == summary["nodes"]
        checks[f"{tag}_kcore_reported_sum"] = summary["kcore"]["core_number_sum_matches_nodes"]
        checks[f"{tag}_kcore_max_matches_csv"] = max(
            int(row["core"]) for row in kcore_rows
        ) == summary["kcore"]["max_core"]

        if kcore_summary_path.exists():
            kcore_summary = json.loads(kcore_summary_path.read_text(encoding="utf-8"))
            level_sum = sum(item["node_count"] for item in kcore_summary.get("level_counts", []))
            checks[f"{tag}_kcore_summary_nodes"] = kcore_summary.get("nodes") == summary["nodes"]
            checks[f"{tag}_kcore_summary_level_sum"] = level_sum == summary["nodes"]
            checks[f"{tag}_kcore_summary_matches_components"] = (
                kcore_summary.get("max_core") == summary["kcore"]["max_core"]
                and kcore_summary.get("max_core_nodes") == summary["kcore"]["max_core_nodes"]
                and kcore_summary.get("undirected_edges")
                == summary.get("undirected_projection_edges")
            )

    if tag == "facebook":
        checks[f"{tag}_strong_skipped_as_undirected"] = summary.get("strong") is None

    details = {
        "nodes": summary["nodes"],
        "scope": summary["scope"],
        "component_node_sums": node_sums,
        "component_counts": component_counts,
        "max_core": summary["kcore"]["max_core"] if summary["kcore"] else None,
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
