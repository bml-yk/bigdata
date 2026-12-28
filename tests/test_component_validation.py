# -*- coding: utf-8 -*-
"""乙的连通性/k-core 验收逻辑离线测试。"""
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

spec = importlib.util.spec_from_file_location(
    "component_validation", SRC / "validate_components.py"
)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def make_artifacts():
    levels = [
        {"core": 0, "node_count": 1},
        {"core": 1, "node_count": 2},
    ]
    csv_rows = [
        {"core": "0", "node_count": "1"},
        {"core": "1", "node_count": "2"},
    ]
    summary = {
        "nodes": 3,
        "undirected_projection_edges": 2,
        "kcore": {
            "max_core": 1,
            "max_core_nodes": 2,
            "max_core_ratio": 0.666667,
            "core_number_sum_matches_nodes": True,
            "undirected_edges": 2,
            "level_counts": levels,
        },
    }
    kcore_summary = {
        "nodes": 3,
        "max_core": 1,
        "max_core_nodes": 2,
        "max_core_ratio": 0.666667,
        "undirected_edges": 2,
        "level_counts": levels,
    }
    return summary, csv_rows, kcore_summary


def test_kcore_artifacts_match_level_by_level():
    summary, csv_rows, kcore_summary = make_artifacts()
    checks, details = validation.compare_kcore_artifacts(
        summary, csv_rows, kcore_summary, True, True
    )

    assert details["required"] is True
    assert all(checks.values()), checks


def test_missing_kcore_files_fail_instead_of_skip():
    summary, _, _ = make_artifacts()
    checks, _ = validation.compare_kcore_artifacts(
        summary, [], None, False, False
    )

    assert checks["kcore_csv_exists"] is False
    assert checks["kcore_summary_json_exists"] is False


def test_level_mismatch_between_csv_and_json_fails():
    summary, csv_rows, kcore_summary = make_artifacts()
    kcore_summary["level_counts"][0]["node_count"] = 99

    checks, _ = validation.compare_kcore_artifacts(
        summary, csv_rows, kcore_summary, True, True
    )

    assert checks["kcore_levels_match_csv"] is False
    assert checks["kcore_json_sum"] is False


def test_components_level_mismatch_with_csv_fails():
    summary, csv_rows, kcore_summary = make_artifacts()
    summary["kcore"]["level_counts"][1]["node_count"] = 99

    checks, _ = validation.compare_kcore_artifacts(
        summary, csv_rows, kcore_summary, True, True
    )

    assert checks["kcore_components_levels_match_csv"] is False


def test_skipped_kcore_is_not_required():
    summary = {"kcore": None}
    checks, details = validation.compare_kcore_artifacts(
        summary, [], None, False, False
    )

    assert checks == {}
    assert details["required"] is False


def test_validate_result_fails_when_kcore_files_are_deleted(tmp_path, monkeypatch):
    import csv
    import json

    summary = {
        "nodes": 1,
        "scope": "sample",
        "undirected_projection_edges": 0,
        "weak": {
            "count": 1,
            "size_sum_matches_nodes": True,
        },
        "strong": None,
        "kcore": {
            "max_core": 0,
            "max_core_nodes": 1,
            "max_core_ratio": 1.0,
            "core_number_sum_matches_nodes": True,
            "undirected_edges": 0,
            "level_counts": [{"core": 0, "node_count": 1}],
        },
    }
    (tmp_path / "missing_kcore_components_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    with open(tmp_path / "missing_kcore_components_sizes.csv", "w",
              encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["kind", "component_count", "node_count"]
        )
        writer.writeheader()
        writer.writerow({"kind": "weak", "component_count": 1, "node_count": 1})

    monkeypatch.setattr(validation, "RESULTS", tmp_path)
    checks, _ = validation.validate_result("missing_kcore")

    assert checks["missing_kcore_kcore_csv_exists"] is False
    assert checks["missing_kcore_kcore_summary_json_exists"] is False
