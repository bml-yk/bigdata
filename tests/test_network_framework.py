# -*- coding: utf-8 -*-
"""Shared network experiment framework tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.network_lab import framework


def _scope(tmp_path: Path) -> framework.ModuleScope:
    (tmp_path / "livejournal_e1_summary.json").write_text(
        json.dumps(
            {
                "dataset": "livejournal",
                "tag": "livejournal_e1",
                "graph_type": "directed",
                "sample_frac": 0.01,
                "sample_mode": "edge",
            }
        ),
        encoding="utf-8",
    )
    return framework.ModuleScope.from_tag("livejournal_e1", results_root=tmp_path)


def test_scope_is_inherited_from_cleaned_input_summary(tmp_path):
    scope = _scope(tmp_path)
    assert scope.dataset == "livejournal"
    assert scope.graph_scope == "sample"
    assert scope.graph_type == "directed"
    assert scope.sample_frac == 0.01
    assert scope.sample_mode == "edge"


def test_summary_round_trip_uses_shared_contract_and_relative_paths(tmp_path):
    scope = _scope(tmp_path)
    path, payload = framework.write_module_summary(
        module="bowtie",
        tag="livejournal_e1",
        scope=scope,
        parameters={"seed": 42},
        input_info={"nodes": 10, "edges": 12},
        result={"answer": 7},
        limitations=["test limitation"],
        script="src/network_lab/bowtie.py",
        root=tmp_path,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )

    assert path == tmp_path / "bowtie" / "livejournal_e1_summary.json"
    assert payload["provenance"]["script"] == "src/network_lab/bowtie.py"
    assert framework.load_module_summary(
        module="bowtie",
        tag="livejournal_e1",
        root=tmp_path,
    ) == payload


def test_result_writer_rejects_non_finite_json(tmp_path):
    with pytest.raises(ValueError, match="NaN"):
        framework.write_json_file(
            tmp_path / "bad.json",
            {"value": float("nan")},
        )


def test_result_loader_fails_closed_for_broken_or_wrong_module(tmp_path):
    target = tmp_path / "bowtie" / "livejournal_e1_summary.json"
    target.parent.mkdir(parents=True)
    target.write_text("{broken", encoding="utf-8")
    assert framework.load_module_summary(
        module="bowtie",
        tag="livejournal_e1",
        root=tmp_path,
    ) is None
