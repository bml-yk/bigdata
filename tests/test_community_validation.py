# -*- coding: utf-8 -*-
"""乙 Issue #4 社区指标和缺文件强校验测试。"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

community_spec = importlib.util.spec_from_file_location(
    "community_analysis", SRC / "04_community.py"
)
community = importlib.util.module_from_spec(community_spec)
community_spec.loader.exec_module(community)

validator_spec = importlib.util.spec_from_file_location(
    "community_validation", SRC / "validate_community.py"
)
validator = importlib.util.module_from_spec(validator_spec)
validator_spec.loader.exec_module(validator)


def test_nmi_is_permutation_invariant_and_perfect_partition():
    labels = [0, 0, 1, 1, 2, 2]
    permuted = [9, 9, 3, 3, 7, 7]

    assert community.nmi(labels, labels) == 1.0
    assert community.nmi(labels, permuted) > 0.999999


def test_community_size_metrics():
    sizes = pd.DataFrame({"size": [4, 2, 1, 1]})

    metrics = community.community_size_metrics(sizes, nodes=8)

    assert metrics["communities"] == 4
    assert metrics["largest_community"] == 4
    assert metrics["largest_community_ratio"] == 0.5
    assert metrics["average_community_size"] == 2.0
    assert metrics["singleton_community_count"] == 2
    assert metrics["singleton_community_ratio"] == 0.5


def test_pairwise_nmi_summary_requires_two_runs():
    summary, pairs = community.pairwise_nmi_summary([])

    assert summary["available"] is False
    assert pairs == []


def test_missing_community_artifacts_fail_closed(tmp_path):
    errors, details = validator.validate_project(tmp_path)

    assert errors
    assert any("facebook_community_summary.json" in item for item in errors)
    assert any("livejournal_e1_lpa_summary.json" in item for item in errors)
    assert details == {}


def test_lpa_repeat_one_fails_instead_of_skipping(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    graph_type = "undirected_projection"
    edge_processing = "canonical_unordered_pairs_self_loops_removed_deduplicated"
    pairwise_payload = {"available": False, "pairs": 0}

    summary = {
        "dataset": "livejournal_e1",
        "scope": "1%",
        "repeat": 1,
        "graph_type": graph_type,
        "edge_processing": edge_processing,
        "unordered_endpoint_pairs_canonicalized": True,
        "reciprocal_edges_collapsed": True,
        "self_loops_removed": True,
        "edges": 1,
        "stability_type": "deterministic_repeat",
        "random_seed_supported": False,
        "pairwise_nmi": pairwise_payload,
    }
    diagnostics = {
        "repeat": 1,
        "graph_type": graph_type,
        "edge_processing": edge_processing,
        "unordered_endpoint_pairs_canonicalized": True,
        "reciprocal_edges_collapsed": True,
        "self_loops_removed": True,
        "edges": 1,
        "stability_type": "deterministic_repeat",
        "random_seed_supported": False,
        "random_stability_claimed": False,
        "pairwise_nmi": pairwise_payload,
    }

    (results_dir / "livejournal_e1_lpa_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    (results_dir / "livejournal_e1_lpa_diagnostics.json").write_text(
        json.dumps(diagnostics), encoding="utf-8"
    )

    with open(results_dir / "livejournal_e1_lpa_stability.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "run", "nodes", "edges", "communities", "largest_community",
            "largest_ratio", "average_community_size",
            "singleton_community_ratio", "graph_type", "edge_processing",
        ])
        writer.writeheader()
        writer.writerow({
            "run": 1,
            "nodes": 2,
            "edges": 1,
            "communities": 2,
            "largest_community": 1,
            "largest_ratio": 0.5,
            "average_community_size": 1.0,
            "singleton_community_ratio": 1.0,
            "graph_type": graph_type,
            "edge_processing": edge_processing,
        })

    with open(results_dir / "livejournal_e1_lpa_pairwise_nmi.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "run_a", "run_b", "nmi", "graph_type",
        ])
        writer.writeheader()

    errors = []
    details = {}
    validator.validate_lpa(tmp_path, errors, details)

    assert errors
    assert any("repeat 必须恰好为 5" in item for item in errors)
    assert any("stability CSV 必须恰好有 5 行" in item for item in errors)
    assert any("C(5,2)=10" in item for item in errors)
