# -*- coding: utf-8 -*-
"""数字大屏数据层测试：所有字段必须来自已合并的正式结果。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import dashboard_data as data  # noqa: E402


def test_scope_labels_use_required_wording():
    assert data.scope_text("full", 1.0) == "全量"
    assert data.scope_text("full", None) == "全量"
    assert data.scope_text("sample", 0.01, "edge") == "1% 边抽样"
    assert data.scope_text("sample", 0.1, "edge") == "10% 边抽样"
    assert data.scope_text("sample", 0.01, "physical_shards") == (
        "1% 物理分片抽样"
    )
    assert data.scope_text("sample", None, "edge") == "抽样（比例未标注）"
    assert data.scope_text(None, None, None) == "口径未标注"


def test_overview_facebook_undirected():
    result = data.load_overview("facebook")
    assert result is not None
    warehouse = result["warehouse"]
    assert warehouse["graph_type"] == "undirected"
    assert warehouse["nodes"] == 4039
    assert warehouse["edges"] == 88234
    assert result["status"] == "数据规模与预期一致"
    assert result["sources"]


def test_overview_livejournal_directed_fields():
    result = data.load_overview("livejournal")
    assert result is not None
    warehouse = result["warehouse"]
    base = result["base"]
    assert warehouse["graph_type"] == "directed"
    assert base["max_out_degree"] == 20293
    assert base["max_in_degree"] == 13906
    assert base["avg_out_degree"] == 14.233


def test_degree_facebook_single_undirected_distribution():
    summary = data.load_degree_summary("facebook")["summary"]
    assert summary["graph_type"] == "undirected"
    distribution = data.load_degree_distribution("facebook")["frame"]
    assert {"degree", "node_count"} <= set(distribution.columns)
    top20 = data.load_top20("facebook")
    assert len(top20) == 20
    assert int(top20.iloc[0]["node_id"]) == 107


def test_degree_livejournal_directed_in_and_out():
    summary = data.load_degree_summary("livejournal")["summary"]
    assert summary["graph_type"] == "directed"
    assert summary["max_out_degree"] == 20293
    assert summary["max_in_degree"] == 13906
    assert summary["out_degree_quantiles"]["p99"] == 142.0
    assert summary["in_degree_quantiles"]["p99"] == 144.0

    distribution = data.load_degree_distribution("livejournal")
    frame = distribution["frame"]
    assert set(frame["direction"].unique()) == {"in", "out"}
    assert len(frame) > 0

    top20 = data.load_top20("livejournal")
    assert {"rank", "node_id", "out_degree", "in_degree"} <= set(
        top20.columns
    )
    assert int(top20.iloc[0]["node_id"]) == 10009
    assert int(top20.iloc[0]["out_degree"]) == 20293


def test_components_facebook_and_livejournal_e1():
    fb = data.load_components("facebook")
    assert fb["primary"]["weak"]["count"] == 1
    assert fb["primary"]["kcore"]["max_core"] == 115
    assert not fb["kcore_sizes"].empty

    lj = data.load_components("livejournal")
    assert lj["primary"]["scope"] == "full"
    assert lj["primary"]["weak"]["count"] == 1876
    assert lj["e1"] is not None
    assert lj["e1"]["sample_frac"] == 0.01
    assert lj["e1"]["strong"]["count"] == 834343
    assert lj["e1"]["kcore"]["max_core"] == 5
    assert not lj["e1_kcore_sizes"].empty


def test_livejournal_e1_components_survive_missing_full_weak_result(
    tmp_path, monkeypatch
):
    (tmp_path / "livejournal_e1_components_summary.json").write_text(
        '{"scope":"sample","sample_frac":0.01}', encoding="utf-8"
    )
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)

    result = data.load_components("livejournal")

    assert result is not None
    assert result["primary"] is None
    assert result["e1"]["sample_frac"] == 0.01


def test_community_facebook_full_louvain():
    payload = data.load_community_results("facebook")
    community = payload["community"]
    assert community["largest_community_ratio"] == 0.135677
    assert community["labelled_node_ratio"] == 0.705125
    assert len(payload["stability"]) == 10
    assert len(payload["pairwise"]) == 45
    assert not payload["circles_details"].empty


def test_community_livejournal_e1_deterministic_lpa():
    payload = data.load_community_results("livejournal")
    summary = payload["summary"]
    assert summary["scope"] == "1%"
    assert summary["graph_type"] == "undirected_projection"
    assert summary["stability_type"] == "deterministic_repeat"
    assert summary["random_seed_supported"] is False
    assert summary["communities"] == 535445
    assert summary["pairwise_nmi"]["mean"] == 1.0
    assert len(payload["details"]) == 5
    assert len(payload["pairwise"]) == 10
    assert payload["diagnostics"]["random_stability_claimed"] is False


def test_pagerank_summary_and_scale_frame():
    pagerank = data.load_pagerank_results()
    assert pagerank is not None
    summary = pagerank["summary"]
    assert summary["parameters"]["repeats"] == 3
    assert len(summary["scale"]) == 5
    assert len(summary["parallel"]) == 3
    assert len(summary["shuffle"]) == 4
    assert summary["best_shuffle_partitions"] == 8
    assert summary["scale_growth"]["peak_frac"] == 1.0

    frame, source = data.load_scale_results("livejournal")
    assert not frame.empty
    assert "livejournal_scale_localall.csv" in source
    text = data.frac_range_text(frame)
    assert "1%–50% 边抽样" in text and "100% 全量" in text


def test_missing_pagerank_summary_is_reported_without_fake_values(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)

    result = data.load_pagerank_results()

    assert result == {
        "summary": None,
        "sources": ["results/livejournal_pagerank_scale_summary.json"],
    }


def test_malformed_result_files_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)
    (tmp_path / "broken.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "broken.csv").write_text(
        'degree,node_count\n"unterminated,1\n', encoding="utf-8"
    )

    assert data._read_json("broken.json") is None
    assert data._read_csv("broken.csv").empty


def test_quality_status_reads_final_acceptance_result():
    result = data.load_quality_status()
    payload = result["payload"]
    assert result["source"] == "results/final_acceptance.json"
    assert payload["all_passed"] is True
    assert payload["passed"] == 16
    assert payload["failed"] == 0
