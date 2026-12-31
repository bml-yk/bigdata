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


def _write_test_graph(root, tag, vertices, edges):
    import pandas as pd

    parquet_root = root / "data" / "parquet"
    edges_dir = parquet_root / tag / "edges"
    vertices_dir = parquet_root / tag / "vertices"
    edges_dir.mkdir(parents=True)
    vertices_dir.mkdir(parents=True)
    pd.DataFrame(edges, columns=["src", "dst"]).astype("int64").to_parquet(
        edges_dir / "part-00000.parquet", index=False
    )
    pd.DataFrame({"id": list(vertices)}).astype("int64").to_parquet(
        vertices_dir / "part-00000.parquet", index=False
    )
    return parquet_root


def test_public_graph_reader_directed_view_cleans_and_records_counts(tmp_path):
    parquet_root = _write_test_graph(
        tmp_path,
        "livejournal_e1",
        [1, 2, 3, 4],
        [(1, 2), (1, 2), (2, 2), (2, 1), (3, 3), (3, 4)],
    )
    graph = framework.load_directed_graph("livejournal_e1", parquet_root=parquet_root)

    assert graph.view == framework.GRAPH_VIEW_DIRECTED
    assert graph.directed is True
    assert graph.nodes.tolist() == [1, 2, 3, 4]
    assert set(map(tuple, graph.edges[["src", "dst"]].to_numpy())) == {
        (1, 2),
        (2, 1),
        (3, 4),
    }
    info = graph.input_info
    assert info["input_edge_rows"] == 6
    assert info["self_loops_removed"] == 2
    assert info["duplicate_edges_removed"] == 1
    assert info["edges"] == 3
    assert info["vertices"] == 4
    assert info["input_paths"] == [
        "data/parquet/livejournal_e1/edges",
        "data/parquet/livejournal_e1/vertices",
    ]


def test_public_graph_reader_undirected_projection_canonicalizes_pairs(tmp_path):
    parquet_root = _write_test_graph(
        tmp_path,
        "facebook",
        [1, 2, 3, 4],
        [(2, 1), (1, 2), (2, 3), (3, 2), (4, 4)],
    )
    graph = framework.load_undirected_projection("facebook", parquet_root=parquet_root)

    assert graph.view == framework.GRAPH_VIEW_UNDIRECTED_PROJECTION
    assert graph.directed is False
    assert set(map(tuple, graph.edges[["src", "dst"]].to_numpy())) == {
        (1, 2),
        (2, 3),
    }
    assert all(graph.edges["src"] < graph.edges["dst"])
    assert graph.input_info["self_loops_removed"] == 1
    assert graph.input_info["duplicate_edges_removed"] == 2
    assert graph.input_info["edges"] == 2


def test_public_graph_reader_adds_missing_endpoints_and_requires_explicit_view(tmp_path):
    parquet_root = _write_test_graph(
        tmp_path, "livejournal_e1", [1, 2], [(2, 3)]
    )
    graph = framework.load_graph(
        "livejournal_e1",
        view=framework.GRAPH_VIEW_DIRECTED,
        parquet_root=parquet_root,
    )
    assert graph.nodes.tolist() == [1, 2, 3]
    assert graph.input_info["missing_endpoint_nodes_added"] == 1

    with pytest.raises(ValueError, match="view"):
        framework.load_graph("livejournal_e1", view="bad", parquet_root=parquet_root)
