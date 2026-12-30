# -*- coding: utf-8 -*-
"""B 交付的分析层资产（社区归属 / 人工圈子归属 / 跨社区边 / k-core）一致性测试。

结果 JSON/CSV 随仓库提交，测试始终校验；节点级 Parquet 位于 gitignore 的
data/parquet/ 下，存在时才校验行数、唯一性与覆盖度。
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PARQUET = ROOT / "data" / "parquet"


def _json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8-sig"))


def _csv(name):
    return pd.read_csv(RESULTS / name, encoding="utf-8-sig")


def _parquet(tag, *parts):
    path = PARQUET.joinpath(tag, "ads", *parts)
    files = sorted(path.glob("part-*.parquet"))
    if not files:
        pytest.skip("节点级 Parquet 未生成（%s）" % path)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ---------- Facebook 人工圈子归属 ----------

def test_facebook_circle_memberships_summary_and_by_ego():
    s = _json("facebook_circle_memberships_summary.json")
    assert s["complete_memberships"] is True
    assert "完整" in s["multi_membership_policy"]
    assert s["total_raw_memberships"] - s["total_outside_memberships"] == s["total_kept_memberships"]
    assert s["total_kept_memberships"] >= s["total_labelled_nodes_per_ego"]
    assert s["total_multi_membership_nodes"] > 0
    assert s["ego_count"] == 10 and len(s["egos"]) == 10

    by_ego = _csv("facebook_circle_memberships_by_ego.csv")
    assert len(by_ego) == s["ego_count"]
    assert int(by_ego["raw_memberships"].sum()) == s["total_raw_memberships"]
    assert int(by_ego["kept_memberships"].sum()) == s["total_kept_memberships"]
    assert int(by_ego["outside_memberships"].sum()) == s["total_outside_memberships"]
    assert int(by_ego["circles"].sum()) == s["total_circles"]
    assert int(by_ego["labelled_nodes"].sum()) == s["total_labelled_nodes_per_ego"]
    assert int(by_ego["multi_membership_nodes"].sum()) == s["total_multi_membership_nodes"]
    assert (by_ego["kept_memberships"] >= by_ego["labelled_nodes"]).all()
    assert (by_ego["max_circles_per_node"] >= 1).all()
    assert int(by_ego["max_circles_per_node"].max()) >= 2


def test_facebook_circle_memberships_parquet_keeps_overlap():
    df = _parquet("facebook", "circle_memberships")
    assert {"node_id", "ego", "circle_id"} <= set(df.columns)
    s = _json("facebook_circle_memberships_summary.json")
    assert len(df) == s["total_kept_memberships"]
    assert df["ego"].nunique() == 10
    # 节点级归属完整保留：同一 (ego, node_id) 可在多个圈子出现
    per_node = df.groupby(["ego", "node_id"]).size()
    assert (per_node > 1).sum() == s["total_multi_membership_nodes"]
    assert per_node.max() == int(_csv("facebook_circle_memberships_by_ego.csv")["max_circles_per_node"].max())
    assert int(per_node.notna().sum()) == s["total_labelled_nodes_per_ego"]


# ---------- Facebook 全图 / ego Louvain 归属 ----------

def test_facebook_louvain_summary_consistent_with_csv():
    s = _json("facebook_louvain_assignments_summary.json")
    assert s["coverage"] == 1.0 and s["covered_nodes"] == s["nodes"] == 4039
    assert s["algorithm"] == "louvain" and s["seed"] == 1
    assert "data/parquet/" in s["assignment_path"] and "graph_views" not in s["assignment_path"]

    comm = _csv("facebook_louvain_community_summary.csv")
    edges = _csv("facebook_louvain_inter_community_edges.csv")
    assert len(comm) == s["communities"] == 16
    assert int(comm["community_size"].sum()) == s["nodes"]
    assert int(comm["community_size"].max()) == s["largest_community"] == 548
    assert int(edges["weight"].sum()) == s["cross_community_edges"]
    assert len(edges) == s["inter_community_edge_pairs"]
    assert int(comm["internal_edges"].sum()) + s["cross_community_edges"] == s["edges"]
    # 跨社区边是无向无序社区对，每条边在两个端点各计一次 external_edges
    assert int(comm["external_edges"].sum()) == 2 * s["cross_community_edges"]
    assert (edges["source_group"] != edges["target_group"]).all()


def test_facebook_louvain_assignment_parquet_covers_all_nodes():
    df = _parquet("facebook", "community_assignments", "algorithm=louvain")
    s = _json("facebook_louvain_assignments_summary.json")
    assert {"node_id", "group_id"} <= set(df.columns)
    assert len(df) == s["nodes"] == df["node_id"].nunique()
    assert df["group_id"].nunique() == s["communities"]
    counts = df["group_id"].value_counts()
    assert int(counts.max()) == s["largest_community"]


def test_facebook_ego_louvain_summary_and_csv():
    s = _json("facebook_ego_louvain_assignments_summary.json")
    assert s["seed"] == 42 and s["ego_count"] == 10
    assert s["covered_nodes_per_ego"] == 1.0
    assert len(s["per_ego"]) == 10
    comm = _csv("facebook_ego_louvain_community_summary.csv")
    edges = _csv("facebook_ego_inter_community_edges.csv")
    assert int(comm["community_size"].sum()) == s["sum_ego_nodes"]
    assert set(comm["ego"].unique()) == set(s["egos"])
    assert set(edges["ego"].unique()) == set(s["egos"])
    # 每个 ego 的社区汇总独立，group_id 带 ego 前缀防止合并
    assert comm["group_id"].str.contains(":community").all()
    assert int(comm["internal_edges"].sum()) + int(edges["weight"].sum()) == int(
        _csv("facebook_circle_memberships_by_ego.csv")["edges"].sum())
    for row in s["per_ego"]:
        assert row["communities"] == int((comm["ego"] == row["ego"]).sum())


def test_facebook_ego_louvain_assignment_parquet_partition_per_ego():
    df = _parquet("facebook", "community_assignments", "algorithm=louvain_ego")
    s = _json("facebook_ego_louvain_assignments_summary.json")
    assert {"node_id", "ego", "group_id"} <= set(df.columns)
    assert len(df) == s["sum_ego_nodes"] == 4089
    assert df["ego"].nunique() == 10
    # 每个 ego 内每个节点恰好一行
    assert not df.duplicated(["ego", "node_id"]).any()
    assert df["group_id"].str.startswith("ego").all()


# ---------- LiveJournal 1% LPA 归属 / 社区汇总 / 跨社区边 ----------

def test_livejournal_lpa_summary_matches_formal_result():
    formal = _json("livejournal_e1_lpa_summary.json")
    s = _json("livejournal_e1_lpa_assignments_summary.json")
    assert formal["vertex_labels_saved"] is True and formal["coverage"] == 1.0
    assert formal["shuffle_partitions"] == 64
    assert formal["communities"] == 535279
    assert s["coverage"] == 1.0 and s["covered_nodes"] == s["nodes"] == 853397
    assert s["communities"] == formal["communities"] == 535279
    assert s["shuffle_partitions"] == formal["shuffle_partitions"] == 64
    assert s["largest_community"] == formal["largest_community"] == 1092
    assert s["singleton_community_ratio"] == pytest.approx(formal["singleton_community_ratio"], abs=1e-6)
    assert s["undirected_edges"] == formal["edges"] == 682014
    assert s["directed_edges"] == 689865
    assert s["sample_frac"] == 0.01 and s["scope"] == "1%"
    assert s["assignment_path"] == formal["assignment_path"]
    assert "graph_views" not in s["assignment_path"]
    assert s["internal_directed_edges"] + s["cross_community_directed_edges"] == s["directed_edges"]
    assert s["cross_community_directed_edges"] > 0 and s["inter_community_edge_pairs"] > 0


def test_livejournal_lpa_top_csv_matches_summary():
    s = _json("livejournal_e1_lpa_assignments_summary.json")
    top = _csv("livejournal_e1_lpa_top_communities.csv")
    top_edges = _csv("livejournal_e1_lpa_top_inter_community_edges.csv")
    assert len(top) == s["top_n"]["communities"] == 100
    assert len(top_edges) == s["top_n"]["inter_community_edges"] == 200
    assert int(top["community_size"].max()) == s["largest_community"]
    assert int(top["rank"].min()) == 1 and int(top["rank"].max()) == 100
    # Top 列表按社区规模 / 跨社区边权重降序
    assert top["community_size"].is_monotonic_decreasing
    assert top_edges["weight"].is_monotonic_decreasing
    assert (top["external_edges"] == top["out_edges"] + top["in_edges"]).all()
    assert int(top["community_size"].sum()) <= s["nodes"]
    assert int(top["internal_edges"].sum()) <= s["internal_directed_edges"]
    assert int(top_edges["weight"].sum()) <= s["cross_community_directed_edges"]


def test_livejournal_lpa_community_summary_and_inter_edges_parquet():
    assign = _parquet("livejournal_e1", "community_assignments", "algorithm=lpa")
    s = _json("livejournal_e1_lpa_assignments_summary.json")
    assert {"node_id", "group_id"} <= set(assign.columns)
    assert len(assign) == s["nodes"] == assign["node_id"].nunique()
    assert assign["group_id"].nunique() == s["communities"]

    summary = _parquet("livejournal_e1", "community_summary")
    assert {"group_id", "community_size", "internal_edges", "out_edges", "in_edges", "external_edges"} <= set(summary.columns)
    assert len(summary) == s["communities"]
    assert int(summary["community_size"].sum()) == s["nodes"]
    assert int(summary["community_size"].max()) == s["largest_community"]
    assert int(summary["internal_edges"].sum()) == s["internal_directed_edges"]
    assert int(summary["out_edges"].sum()) == s["cross_community_directed_edges"]
    assert int(summary["in_edges"].sum()) == s["cross_community_directed_edges"]

    inter = _parquet("livejournal_e1", "inter_community_edges")
    assert {"source_group", "target_group", "weight"} <= set(inter.columns)
    assert len(inter) == s["inter_community_edge_pairs"]
    assert int(inter["weight"].sum()) == s["cross_community_directed_edges"]
    assert (inter["source_group"] != inter["target_group"]).all()


# ---------- k-core 节点级归属与核心层 ----------

@pytest.mark.parametrize("tag,summary_file,formal_file", [
    ("facebook", "facebook_core_assignments_summary.json", "facebook_kcore_summary.json"),
    ("livejournal_e1", "livejournal_e1_core_assignments_summary.json", "livejournal_e1_kcore_summary.json"),
])
def test_core_assignments_summary_matches_formal_kcore(tag, summary_file, formal_file):
    s = _json(summary_file)
    formal = _json(formal_file)
    assert s["coverage"] == 1.0 and s["covered_nodes"] == s["nodes"] == formal["nodes"]
    assert s["algorithm"] == "k_core" and s["graph_type"] == "undirected_projection"
    assert s["max_core"] == formal["max_core"]
    assert s["max_core_nodes"] == formal["max_core_nodes"]
    assert s["input_edges"] == formal["input_edges"]
    assert s["undirected_edges"] == formal["undirected_edges"]
    assert s["self_loops_removed"] == formal["self_loops_removed"]
    assert s["core_number_sum_matches_nodes"] is True
    assert "graph_views" not in s["assignment_path"]

    layers = _csv(Path(s["core_layer_structure_csv"]).name)
    assert {"core", "node_count", "nodes_remaining"} <= set(layers.columns)
    assert int(layers["node_count"].sum()) == s["nodes"]
    max_row = layers[layers["core"] == s["max_core"]]
    assert len(max_row) == 1 and int(max_row["node_count"].iloc[0]) == s["max_core_nodes"]
    assert int(layers["nodes_remaining"].min()) == s["max_core_nodes"]
    counts = dict(zip(layers["core"].astype(int), layers["node_count"].astype(int)))
    levels = s["level_counts"]
    if isinstance(levels, list):
        levels = {item["core"]: item["node_count"] for item in levels}
    assert counts == {int(k): int(v) for k, v in levels.items()}


@pytest.mark.parametrize("tag,summary_file", [
    ("facebook", "facebook_core_assignments_summary.json"),
    ("livejournal_e1", "livejournal_e1_core_assignments_summary.json"),
])
def test_core_assignment_parquet_covers_every_node(tag, summary_file):
    df = _parquet(tag, "core_assignments")
    s = _json(summary_file)
    assert {"node_id", "core_number"} <= set(df.columns)
    assert len(df) == s["nodes"] == df["node_id"].nunique()
    assert int(df["core_number"].min()) == s["min_core"]
    assert int(df["core_number"].max()) == s["max_core"]
    assert int((df["core_number"] == s["max_core"]).sum()) == s["max_core_nodes"]
    assert df["core_number"].notna().all()


# ---------- 页面只依赖的资产路径存在 ----------

def test_b_result_files_have_dataset_and_scope_columns():
    csv_files = [
        "facebook_circle_memberships_by_ego.csv",
        "facebook_louvain_community_summary.csv",
        "facebook_louvain_inter_community_edges.csv",
        "facebook_ego_louvain_community_summary.csv",
        "facebook_ego_inter_community_edges.csv",
        "livejournal_e1_lpa_top_communities.csv",
        "livejournal_e1_lpa_top_inter_community_edges.csv",
    ]
    for name in csv_files:
        df = _csv(name)
        assert "dataset" in df.columns and "scope" in df.columns, name
        assert len(df) > 0, name

    json_files = [
        "facebook_circle_memberships_summary.json",
        "facebook_louvain_assignments_summary.json",
        "facebook_ego_louvain_assignments_summary.json",
        "facebook_core_assignments_summary.json",
        "livejournal_e1_core_assignments_summary.json",
        "livejournal_e1_lpa_assignments_summary.json",
    ]
    for name in json_files:
        s = _json(name)
        assert s.get("dataset") and s.get("scope") and "sample_frac" in s, name
