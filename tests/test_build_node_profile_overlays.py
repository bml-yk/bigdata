# -*- coding: utf-8 -*-
"""Offline overlay exporter tests using temporary Parquet inputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_node_profile_overlays as exporter  # noqa: E402
from src import check_results  # noqa: E402
from src.node_profile import view_nodes_sha256  # noqa: E402


def _node(node_id, directed=False, degree=1):
    attributes = {"pagerank": 0.2}
    if directed:
        attributes.update({
            "in_degree": degree - 1,
            "out_degree": 1,
            "sample_degree": degree,
        })
    return {
        "id": f"livejournal:{node_id}" if directed else f"facebook:698:{node_id}",
        "source_id": str(node_id),
        "label": str(node_id),
        "kind": "person",
        "degree": degree,
        "is_focus": node_id == 1,
        "memberships": {},
        "attributes": attributes,
        "x": float(node_id) / 10,
        "y": 0.0,
    }


def _view(dataset, node_ids=(1, 2, 3)):
    directed = dataset == "livejournal"
    ids = sorted(node_ids)
    nodes = [_node(node_id, directed=directed) for node_id in ids]
    edges = [
        {
            "source": nodes[index]["id"],
            "target": nodes[(index + 1) % len(nodes)]["id"],
            "weight": 1,
        }
        for index in range(len(nodes))
    ]
    scope = {
        "tag": "facebook" if not directed else "livejournal_e1",
        "scope": "full" if not directed else "sample",
        "visual_sample": directed,
        "selection": "测试",
        "sample_frac": 1.0 if not directed else 0.01,
    }
    if not directed:
        scope["ego"] = 698
    else:
        scope["sample_mode"] = "edge"
    return {
        "schema_version": "1.0",
        "dataset": dataset,
        "view_id": (
            "livejournal_hub_neighborhood"
            if directed
            else "facebook_ego_698"
        ),
        "view_kind": "node_network",
        "directed": directed,
        "scope": scope,
        "layout": {
            "engine": "test",
            "seed": 1,
            "iterations": 1,
            "coordinates": "normalized",
        },
        "groupings": [],
        "nodes": nodes,
        "edges": edges,
        "view_summary": {"nodes": len(nodes), "edges": len(edges)},
    }


def _write_graph(results_root, dataset, view):
    ds_root = results_root / "graph_views" / dataset
    (ds_root / "local").mkdir(parents=True)
    relative = "local/view.json"
    (ds_root / relative).write_text(
        json.dumps(view, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "schema_version": "1.0",
        "dataset": dataset,
        "graph_type": "directed" if view["directed"] else "undirected",
        "default_view": view["view_id"],
        "views": [{
            "id": view["view_id"],
            "title": "测试视图",
            "path": relative,
            "view_kind": "node_network",
            "nodes": len(view["nodes"]),
            "edges": len(view["edges"]),
            "recommended": True,
            "scope": view["scope"],
        }],
    }
    (ds_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )


def _write_parquet(path, columns):
    path.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        name: pa.array(values)
        for name, values in columns.items()
    })
    pq.write_table(table, path / "part-00000.parquet")


def _facebook_assets(parquet_root):
    _write_parquet(
        parquet_root / "facebook" / "ads" / "core_assignments",
        {
            "node_id": [999, 1, 3, 2],
            "core_number": [7, 2, 1, 2],
        },
    )
    _write_parquet(
        parquet_root
        / "facebook"
        / "ads"
        / "community_assignments"
        / "algorithm=louvain_ego",
        {
            "ego": [700, 698, 698],
            "node_id": [3, 1, 2],
            "group_id": ["ego700:community1", "ego698:community1", "ego698:community1"],
        },
    )


def _livejournal_assets(parquet_root):
    _write_parquet(
        parquet_root / "livejournal_e1" / "ads" / "core_assignments",
        {"node_id": [999, 1, 2, 3], "core_number": [9, 1, 2, 1]},
    )
    _write_parquet(
        parquet_root
        / "livejournal_e1"
        / "ads"
        / "community_assignments"
        / "algorithm=lpa",
        {
            "node_id": [999, 1, 2, 3],
            "group_id": ["lpa_9", "lpa_1", "lpa_2", "lpa_1"],
        },
    )
    _write_parquet(
        parquet_root
        / "_derived"
        / "livejournal_e1"
        / "ads"
        / "bowtie_assignments",
        {
            "node_id": [999, 1, 2, 3],
            "scc_id": [999, 1, 2, 1],
            "region": ["in", "core", "out", "tendrils"],
        },
    )


def test_facebook_export_contains_only_view_nodes_and_ego_louvain(tmp_path):
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    output_root = results_root / "node_profiles"
    view = _view("facebook")
    _write_graph(results_root, "facebook", view)
    _facebook_assets(parquet_root)

    summaries = exporter.build_overlays_for_dataset(
        "facebook",
        parquet_root=parquet_root,
        results_root=results_root,
        output_root=output_root,
    )
    assert summaries[0]["status"] == "written"
    output = output_root / "facebook" / "facebook_ego_698.json"
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["module"] == "node_profile_overlay"
    assert payload["view_nodes_sha256"] == view_nodes_sha256(view)
    assert set(payload["nodes"]) == {"1", "2", "3"}
    assert "999" not in payload["nodes"]
    assert payload["nodes"]["1"]["core_number"]["value"] == 2
    assert (
        payload["nodes"]["1"]["memberships"]["louvain_ego"]["value"]
        == "ego698:community1"
    )
    assert "memberships" not in payload["nodes"]["3"]
    assert payload["provenance"]["inputs"] == [
        "data/parquet/facebook/ads/community_assignments/algorithm=louvain_ego",
        "data/parquet/facebook/ads/core_assignments",
    ]
    assert not check_results.find_absolute_paths(output.read_text(encoding="utf-8"))


def test_livejournal_export_uses_e1_folder_and_extracts_three_fields(tmp_path):
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    output_root = results_root / "node_profiles"
    view = _view("livejournal")
    _write_graph(results_root, "livejournal", view)
    _livejournal_assets(parquet_root)

    summaries = exporter.build_overlays_for_dataset(
        "livejournal",
        parquet_root=parquet_root,
        results_root=results_root,
        output_root=output_root,
    )
    assert summaries[0]["status"] == "written"
    output = (
        output_root
        / "livejournal_e1"
        / "livejournal_hub_neighborhood.json"
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["tag"] == "livejournal_e1"
    assert set(payload["nodes"]) == {"1", "2", "3"}
    assert payload["nodes"]["1"]["core_number"]["value"] == 1
    assert payload["nodes"]["1"]["memberships"]["lpa"]["value"] == "lpa_1"
    assert payload["nodes"]["1"]["bowtie_region"]["value"] == "core"
    assert "999" not in payload["nodes"]


def test_missing_all_derived_inputs_skips_instead_of_writing_empty_shell(tmp_path):
    results_root = tmp_path / "results"
    output_root = results_root / "node_profiles"
    view = _view("facebook")
    _write_graph(results_root, "facebook", view)

    summaries = exporter.build_overlays_for_dataset(
        "facebook",
        parquet_root=tmp_path / "missing-parquet",
        results_root=results_root,
        output_root=output_root,
    )
    assert summaries[0]["status"] == "skipped_missing_inputs"
    assert not output_root.exists()


def test_duplicate_assignment_for_view_node_is_rejected(tmp_path):
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    output_root = results_root / "node_profiles"
    view = _view("facebook")
    _write_graph(results_root, "facebook", view)
    _write_parquet(
        parquet_root / "facebook" / "ads" / "core_assignments",
        {"node_id": [1, 1], "core_number": [2, 3]},
    )
    with pytest.raises(ValueError, match="重复节点"):
        exporter.build_overlays_for_dataset(
            "facebook",
            parquet_root=parquet_root,
            results_root=results_root,
            output_root=output_root,
        )


def test_invalid_bowtie_region_fails_closed(tmp_path):
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    output_root = results_root / "node_profiles"
    view = _view("livejournal")
    _write_graph(results_root, "livejournal", view)
    _write_parquet(
        parquet_root
        / "_derived"
        / "livejournal_e1"
        / "ads"
        / "bowtie_assignments",
        {"node_id": [1], "region": ["unknown"]},
    )
    with pytest.raises(ValueError, match="region 非法"):
        exporter.build_overlays_for_dataset(
            "livejournal",
            parquet_root=parquet_root,
            results_root=results_root,
            output_root=output_root,
        )
