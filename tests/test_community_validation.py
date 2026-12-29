# -*- coding: utf-8 -*-
"""乙 Issue #4 社区指标和缺文件强校验测试。"""
import importlib.util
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
