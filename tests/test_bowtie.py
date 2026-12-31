# -*- coding: utf-8 -*-
"""Module 1 bow-tie algorithm and artifact tests."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.network_lab import bowtie
from src.network_lab.framework import load_module_summary


def _edge_frame(rows):
    return pd.DataFrame(rows, columns=["src", "dst"])


def _classic_edges():
    return _edge_frame(
        [
            (1, 2),
            (2, 1),
            (3, 1),
            (4, 3),
            (2, 5),
            (5, 6),
            (3, 7),
            (7, 5),
            (3, 8),
            (8, 9),
            (10, 11),
            (11, 5),
        ]
    )


def test_classifies_all_six_regions_with_exclusive_partition():
    analysis = bowtie.analyze_bowtie(range(1, 13), _classic_edges())
    assignment = dict(
        zip(analysis.assignments["node_id"], analysis.assignments["region"])
    )

    assert assignment == {
        1: "core",
        2: "core",
        3: "in",
        4: "in",
        5: "out",
        6: "out",
        7: "tubes",
        8: "tendrils",
        9: "tendrils",
        10: "tendrils",
        11: "tendrils",
        12: "disconnected",
    }
    counts = dict(zip(analysis.regions["region"], analysis.regions["node_count"]))
    assert counts == {
        "in": 2,
        "core": 2,
        "out": 2,
        "tubes": 1,
        "tendrils": 4,
        "disconnected": 1,
    }
    assert sum(counts.values()) == len(assignment)


def test_preserves_direction_and_calculates_reciprocity():
    analysis = bowtie.analyze_bowtie(range(1, 13), _classic_edges())
    flows = {
        (row.source_region, row.target_region): int(row.edge_count)
        for row in analysis.flows.itertuples(index=False)
    }
    regions = {
        row.region: row
        for row in analysis.regions.itertuples(index=False)
    }

    assert flows[("in", "core")] == 1
    assert flows[("core", "in")] == 0
    assert flows[("core", "out")] == 1
    assert flows[("tubes", "out")] == 1
    assert regions["core"].reciprocity_rate == 1.0
    assert regions["in"].reciprocity_rate == 0.0


def test_main_scc_ties_are_broken_by_internal_edges_then_minimum_id():
    edges = _edge_frame(
        [
            (1, 2),
            (2, 1),
            (3, 4),
            (4, 3),
            (3, 5),
            (5, 3),
        ]
    )
    analysis = bowtie.analyze_bowtie(range(1, 6), edges)

    # {3,4,5} and its three internal directed edges beat {1,2}.
    assert analysis.main_scc["scc_id"] == 3
    assert analysis.main_scc["node_count"] == 3


def test_cleaning_removes_duplicates_and_self_loops():
    edges = _edge_frame([(1, 2), (1, 2), (2, 2), (2, 1)])
    analysis = bowtie.analyze_bowtie([1, 2, 3], edges)
    assert analysis.directed_edges == 2
    assert analysis.main_scc["node_count"] == 2
    assert set(analysis.assignments["node_id"]) == {1, 2, 3}


def test_full_pipeline_writes_versioned_results_and_assignments(tmp_path):
    results_root = tmp_path / "results"
    parquet_root = tmp_path / "parquet"
    results_root.mkdir()
    (results_root / "livejournal_toy_summary.json").write_text(
        json.dumps(
            {
                "dataset": "livejournal",
                "tag": "livejournal_toy",
                "graph_type": "directed",
                "sample_frac": 0.5,
                "sample_mode": "edge",
                "edges": 12,
            }
        ),
        encoding="utf-8",
    )
    edges_dir = parquet_root / "livejournal_toy" / "edges"
    vertices_dir = parquet_root / "livejournal_toy" / "vertices"
    edges_dir.mkdir(parents=True)
    vertices_dir.mkdir(parents=True)
    _classic_edges().to_parquet(edges_dir / "part-00000.parquet", index=False)
    pd.DataFrame({"id": range(1, 13)}).to_parquet(
        vertices_dir / "part-00000.parquet",
        index=False,
    )

    summary_path, payload = bowtie.run_bowtie(
        tag="livejournal_toy",
        results_root=results_root,
        parquet_root=parquet_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )

    assert summary_path.is_file()
    assert payload["result"]["checks"]["matches_input_nodes"] is True
    assert (results_root / "bowtie" / "livejournal_toy_regions.csv").is_file()
    assert (results_root / "bowtie" / "livejournal_toy_flows.csv").is_file()
    assignment_part = (
        parquet_root
        / "_derived"
        / "livejournal_toy"
        / "ads"
        / "bowtie_assignments"
        / "part-00000.parquet"
    )
    assert assignment_part.is_file()
    assert pd.read_parquet(assignment_part).shape[0] == 12
    loaded = load_module_summary(
        module="bowtie",
        tag="livejournal_toy",
        root=results_root,
    )
    assert loaded == payload


def test_oversized_full_graph_is_rejected_before_sampling_or_writing(tmp_path):
    results_root = tmp_path / "results"
    results_root.mkdir()
    (results_root / "livejournal_summary.json").write_text(
        json.dumps(
            {
                "dataset": "livejournal",
                "tag": "livejournal",
                "graph_type": "directed",
                "sample_frac": 1.0,
                "edges": 68_993_773,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="不会静默缩小|超过本机"):
        bowtie.run_bowtie(
            tag="livejournal",
            results_root=results_root,
            parquet_root=tmp_path / "parquet",
            max_edges=2_000_000,
        )
    assert not (results_root / "bowtie").exists()
