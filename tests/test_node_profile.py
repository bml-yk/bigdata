# -*- coding: utf-8 -*-
"""Pure node-profile contract, missing-state, and comparison tests."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import node_profile as profile  # noqa: E402


def _node(node_id, degree, pagerank, *, memberships=None, attributes=None):
    attrs = {}
    if pagerank is not None:
        attrs["pagerank"] = pagerank
    attrs.update(attributes or {})
    return {
        "id": f"facebook:698:{node_id}",
        "source_id": str(node_id),
        "label": f"节点{node_id}",
        "kind": "person",
        "degree": degree,
        "is_focus": node_id == 1,
        "memberships": memberships or {},
        "attributes": attrs,
        "x": float(node_id) / 10,
        "y": float(node_id) / 20,
    }


def _facebook_view():
    nodes = [
        _node(
            1,
            3,
            0.30,
            memberships={
                "circle": ["circleA", "circleB"],
                "louvain_ego": "A",
            },
        ),
        _node(2, 3, 0.30, memberships={"louvain_ego": "A"}),
        _node(3, 2, 0.20, memberships={"louvain_ego": "A"}),
        _node(4, 2, 0.10, memberships={"louvain_ego": "B"}),
        _node(5, 1, 0.05, memberships={"louvain_ego": "B"}),
        _node(6, 1, 0.05, memberships={"louvain_ego": "B"}),
    ]
    pairs = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 5), (4, 6))
    edges = [
        {
            "source": f"facebook:698:{source}",
            "target": f"facebook:698:{target}",
            "weight": 1,
        }
        for source, target in pairs
    ]
    return {
        "schema_version": "1.0",
        "dataset": "facebook",
        "view_id": "facebook_ego_698",
        "view_kind": "node_network",
        "directed": False,
        "scope": {
            "tag": "facebook",
            "scope": "full",
            "visual_sample": False,
            "selection": "测试",
            "sample_frac": 1.0,
            "ego": 698,
        },
        "layout": {
            "engine": "test",
            "seed": 1,
            "iterations": 1,
            "coordinates": "normalized",
        },
        "groupings": [],
        "nodes": nodes,
        "edges": edges,
        "view_summary": {"nodes": 6, "edges": 6},
    }


def _directed_view():
    definitions = {
        1: (1, 2, 0.35),
        2: (1, 1, 0.25),
        3: (1, 1, 0.20),
        4: (2, 1, 0.20),
    }
    nodes = []
    for node_id, (in_degree, out_degree, score) in definitions.items():
        nodes.append({
            "id": f"livejournal:{node_id}",
            "source_id": str(node_id),
            "label": f"LJ {node_id}",
            "kind": "person",
            "degree": in_degree + out_degree,
            "is_focus": node_id == 1,
            "memberships": {
                "lpa": "lpa_1" if node_id <= 2 else "lpa_2",
            },
            "attributes": {
                "in_degree": in_degree,
                "out_degree": out_degree,
                "sample_degree": in_degree + out_degree,
                "pagerank": score,
            },
            "x": float(node_id) / 10,
            "y": float(node_id) / 20,
        })
    edges = [
        ("livejournal:1", "livejournal:2"),
        ("livejournal:1", "livejournal:3"),
        ("livejournal:2", "livejournal:4"),
        ("livejournal:3", "livejournal:4"),
        ("livejournal:4", "livejournal:1"),
    ]
    return {
        "schema_version": "1.0",
        "dataset": "livejournal",
        "view_id": "livejournal_hub_neighborhood",
        "view_kind": "node_network",
        "directed": True,
        "scope": {
            "tag": "livejournal_e1",
            "scope": "sample",
            "visual_sample": True,
            "selection": "测试",
            "sample_frac": 0.01,
            "sample_mode": "edge",
        },
        "layout": {
            "engine": "test",
            "seed": 1,
            "iterations": 1,
            "coordinates": "normalized",
        },
        "groupings": [],
        "nodes": nodes,
        "edges": [
            {"source": source, "target": target, "weight": 1}
            for source, target in edges
        ],
        "view_summary": {"nodes": 4, "edges": 5},
    }


def _overlay(dataset, view, node_fields):
    return {
        "schema_version": "1.0",
        "module": "node_profile_overlay",
        "dataset": dataset,
        "tag": view["scope"]["tag"],
        "view_id": view["view_id"],
        "view_nodes_sha256": profile.view_nodes_sha256(view),
        "view_scope": view["scope"],
        "provenance": {
            "script": "src/build_node_profile_overlays.py",
            "inputs": ["data/parquet/test"],
        },
        "nodes": node_fields,
    }


def test_find_node_uses_source_id_and_has_stable_internal_fallback():
    view = _facebook_view()
    assert profile.find_node(view, "2")["source_id"] == "2"
    assert profile.find_node(view, "facebook:698:3")["source_id"] == "3"
    assert profile.find_node(view, "missing") is None


def test_missing_source_id_falls_back_to_internal_id_and_is_recorded():
    view = _facebook_view()
    view["nodes"][0].pop("source_id")
    result = profile.build_node_profile(
        "facebook", view, "facebook:698:1"
    )
    assert result["node"]["source_id"] == "facebook:698:1"
    assert result["node"]["source_id_fallback"] is True


def test_pagerank_ranking_is_view_local_and_breaks_ties_by_source_id():
    ranks = profile.rank_pagerank(_facebook_view())
    assert ranks["facebook:698:1"]["rank"] == 1
    assert ranks["facebook:698:2"]["rank"] == 2
    assert ranks["facebook:698:1"]["score"] == ranks["facebook:698:2"]["score"]
    assert ranks["facebook:698:1"]["eligible_nodes"] == 6
    assert math.isclose(ranks["facebook:698:1"]["percentile"], 1.0)
    assert math.isclose(ranks["facebook:698:6"]["percentile"], 2 / 6)
    assert math.isclose(ranks["facebook:698:3"]["percentile"], 4 / 6)
    assert math.isclose(ranks["facebook:698:4"]["percentile"], 3 / 6)


def test_invalid_pagerank_values_are_not_treated_as_zero_or_ranked():
    view = _facebook_view()
    view["nodes"][0]["attributes"]["pagerank"] = -1
    view["nodes"][1]["attributes"]["pagerank"] = float("nan")
    view["nodes"][2]["attributes"]["pagerank"] = "0.2"
    ranks = profile.rank_pagerank(view)
    assert "facebook:698:1" not in ranks
    assert "facebook:698:2" not in ranks
    assert "facebook:698:3" not in ranks
    first = profile.build_node_profile("facebook", view, "1")
    second = profile.build_node_profile("facebook", view, "2")
    third = profile.build_node_profile("facebook", view, "3")
    assert first["fields"]["pagerank"]["status"] == profile.STATUS_INVALID
    assert second["fields"]["pagerank"]["status"] == profile.STATUS_INVALID
    assert third["fields"]["pagerank"]["status"] == profile.STATUS_INVALID


def test_undirected_profile_uses_jaccard_and_two_community_counts():
    view = _facebook_view()
    result = profile.build_node_profile("facebook", view, "1")
    assert result["fields"]["connection"]["value"] == {
        "mode": "undirected",
        "degree": 3,
    }
    connection = result["fields"]["community_connections"]["value"]
    assert connection["total_neighbors"] == 3
    assert connection["same_community"] == 2
    assert connection["cross_community"] == 1
    assert math.isclose(connection["cross_ratio"], 1 / 3)
    assert connection["coverage"] == 1.0
    distribution = {
        item["community_id"]: item["neighbor_count"]
        for item in connection["neighbor_communities"]
    }
    assert distribution == {"A": 2, "B": 1}

    similarities = profile.build_connection_similarity(view, "1", limit=5)
    assert similarities["status"] == profile.STATUS_AVAILABLE
    by_node = {
        item["source_id"]: item["similarity"]
        for item in similarities["value"]
    }
    assert math.isclose(by_node["2"], 1 / 5)
    node_3_to_6 = profile.build_connection_similarity(view, "3", limit=5)
    node_6 = next(
        item for item in node_3_to_6["value"] if item["source_id"] == "6"
    )
    assert node_6["similarity"] == 0.0


def test_overlapping_circles_are_not_used_as_exclusive_community():
    view = _facebook_view()
    assert profile.build_node_profile("facebook", view, "1")[
        "fields"
    ]["memberships"]["circle"]["value"] == ["circleA", "circleB"]
    for node in view["nodes"]:
        node["memberships"].pop("louvain_ego", None)
    result = profile.build_node_profile("facebook", view, "1")
    assert result["fields"]["community_connections"]["status"] == profile.STATUS_MISSING


def test_directed_profile_separates_in_out_and_cross_community_ratios():
    result = profile.build_node_profile(
        "livejournal", _directed_view(), "1"
    )
    assert result["fields"]["connection"]["value"] == {
        "mode": "directed",
        "in_degree": 1,
        "out_degree": 2,
        "sample_degree": 3,
    }
    value = result["fields"]["community_connections"]["value"]
    assert value["mode"] == "directed"
    assert value["out"]["same_community"] == 1
    assert value["out"]["cross_community"] == 1
    assert math.isclose(value["out"]["cross_ratio"], 0.5)
    assert value["in"]["same_community"] == 0
    assert value["in"]["cross_community"] == 1
    assert value["in"]["cross_ratio"] == 1.0


def test_missing_core_is_not_zero_and_out_of_scope_bowtie_is_explicit():
    result = profile.build_node_profile("facebook", _facebook_view(), "1")
    assert result["fields"]["core_number"]["status"] == profile.STATUS_MISSING
    assert result["fields"]["core_number"]["value"] is None
    assert result["fields"]["bowtie_region"]["status"] == profile.STATUS_SCOPE_MISMATCH


def test_overlay_scope_hash_and_core_conflict_fail_closed():
    view = _facebook_view()
    fields = {
        "1": {
            "core_number": {
                "value": 2,
                "scope": "undirected_projection",
                "source": "data/parquet/facebook/ads/core_assignments",
            },
            "memberships": {
                "louvain_ego": {
                    "value": "A",
                    "algorithm": "louvain_ego",
                    "tag": "facebook",
                    "ego": 698,
                }
            },
        }
    }
    overlay = _overlay("facebook", view, fields)
    valid = profile.build_node_profile(
        "facebook", view, "1", overlay=overlay
    )
    assert valid["fields"]["core_number"]["value"] == 2

    bad_dataset = dict(overlay, dataset="livejournal")
    mismatch = profile.build_node_profile(
        "facebook", view, "1", overlay=bad_dataset
    )
    assert mismatch["fields"]["core_number"]["status"] == profile.STATUS_SCOPE_MISMATCH

    bad_hash = dict(overlay, view_nodes_sha256="0" * 64)
    invalid = profile.build_node_profile(
        "facebook", view, "1", overlay=bad_hash
    )
    assert invalid["fields"]["core_number"]["status"] == profile.STATUS_INVALID

    view["nodes"][0]["attributes"]["core_number"] = 9
    conflict = profile.build_node_profile(
        "facebook", view, "1", overlay=overlay
    )
    assert conflict["fields"]["core_number"]["status"] == profile.STATUS_INVALID
    assert "冲突" in conflict["fields"]["core_number"]["reason"]


def test_livejournal_overlay_exports_core_lpa_and_bowtie_only_for_e1():
    view = _directed_view()
    overlay = _overlay(
        "livejournal",
        view,
        {
            "1": {
                "core_number": {
                    "value": 1,
                    "scope": "undirected_projection",
                    "source": "data/parquet/livejournal_e1/ads/core_assignments",
                },
                "memberships": {
                    "lpa": {
                        "value": "lpa_1",
                        "algorithm": "lpa",
                        "tag": "livejournal_e1",
                    }
                },
                "bowtie_region": {
                    "value": "core",
                    "label": "SCC 强连通核心",
                    "tag": "livejournal_e1",
                    "source": "data/parquet/_derived/livejournal_e1/ads/bowtie_assignments",
                },
            }
        },
    )
    result = profile.build_node_profile(
        "livejournal", view, "1", overlay=overlay
    )
    assert result["fields"]["core_number"]["value"] == 1
    assert result["fields"]["bowtie_region"]["value"]["region"] == "core"

    other_view = dict(view, scope=dict(view["scope"], tag="livejournal_e2"))
    other_overlay = dict(overlay, tag="livejournal_e2", view_id=view["view_id"])
    other_overlay["view_nodes_sha256"] = profile.view_nodes_sha256(other_view)
    other = profile.build_node_profile(
        "livejournal", other_view, "1", overlay=other_overlay
    )
    assert other["fields"]["bowtie_region"]["status"] == profile.STATUS_SCOPE_MISMATCH


def test_compare_nodes_returns_directional_common_neighbors_and_shared_circle():
    view = _directed_view()
    result = profile.compare_nodes("livejournal", view, "1", "2")
    assert result["status"] == profile.STATUS_AVAILABLE
    assert result["common_neighbors"]["mode"] == "directed"
    assert result["common_neighbors"]["out"]["common_count"] == 0
    assert result["common_neighbors"]["in"]["common_count"] == 0
    same_node = profile.compare_nodes("livejournal", view, "1", "1")
    assert same_node["status"] == profile.STATUS_INVALID

    facebook = _facebook_view()
    comparable = profile.compare_nodes("facebook", facebook, "1", "2")
    assert comparable["common_neighbors"]["common"] == ["3"]
    assert comparable["circle_comparison"]["status"] == profile.STATUS_MISSING
    assert comparable["community_comparison"]["value"]["same"] is True


def test_isolated_node_similarity_is_missing_not_zero_filled():
    view = _facebook_view()
    view["edges"] = [edge for edge in view["edges"] if "6" not in edge["source"] and "6" not in edge["target"]]
    result = profile.build_node_profile("facebook", view, "6")
    assert result["connection_similarity"]["status"] == profile.STATUS_MISSING
    assert result["connection_similarity"]["value"] == []


@pytest.mark.parametrize("invalid", [-0.1, float("inf"), "0.2", True])
def test_invalid_page_rank_types_are_rejected(invalid):
    view = _facebook_view()
    view["nodes"][0]["attributes"]["pagerank"] = invalid
    result = profile.build_node_profile("facebook", view, "1")
    assert result["fields"]["pagerank"]["status"] == profile.STATUS_INVALID
