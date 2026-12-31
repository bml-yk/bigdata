# -*- coding: utf-8 -*-
"""Unified network result validator tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from src import validate_network_results as validator


ROOT = Path(__file__).resolve().parent.parent


def test_real_bowtie_result_passes_unified_validator():
    errors, payloads = validator.validate_results(ROOT / "results")
    assert errors == []
    assert any(
        item["module"] == "bowtie" and item["tag"] == "livejournal_e1"
        for item in payloads
    )
    assert any(
        item["module"] == "aggregation" and item["tag"] == "livejournal_e1"
        for item in payloads
    )


def test_bowtie_validator_rejects_missing_region_and_bad_flow_sum(tmp_path):
    payload = json.loads(
        (
            ROOT
            / "results"
            / "bowtie"
            / "livejournal_e1_summary.json"
        ).read_text(encoding="utf-8")
    )
    broken = copy.deepcopy(payload)
    broken["result"]["regions"].pop()
    errors = validator.validate_bowtie_result(broken, ROOT / "results")
    assert any("6 个区域" in error for error in errors)

    broken = copy.deepcopy(payload)
    broken["result"]["flows"][0]["edge_count"] += 1
    errors = validator.validate_bowtie_result(broken, ROOT / "results")
    assert any("流向矩阵合计" in error for error in errors)


def test_aggregation_validator_rejects_bad_reciprocity_and_scope():
    payload = json.loads(
        (
            ROOT
            / "results"
            / "aggregation"
            / "livejournal_e1_summary.json"
        ).read_text(encoding="utf-8")
    )
    broken = copy.deepcopy(payload)
    broken["result"]["metrics"]["reciprocity"]["value"][
        "reciprocal_ordered_edges"
    ] += 1
    errors = validator.validate_aggregation_result(
        broken, ROOT / "results"
    )
    assert any("互惠率" in error for error in errors)

    broken = copy.deepcopy(payload)
    broken["scope"]["graph_scope"] = "full"
    errors = validator.validate_aggregation_result(
        broken, ROOT / "results"
    )
    assert any("1% 样本口径" in error for error in errors)
