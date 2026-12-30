# -*- coding: utf-8 -*-
"""验收规则本身的离线测试。"""
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import check_results  # noqa: E402


def test_degree_contract_distinguishes_directed_and_undirected():
    assert check_results.degree_contract_errors(
        "facebook", {"avg_degree", "max_degree"}
    ) == []
    assert check_results.degree_contract_errors(
        "facebook", {"avg_out_degree", "max_degree"}
    )
    assert check_results.degree_contract_errors(
        "livejournal", {"avg_out_degree", "max_in_degree"}
    ) == []
    assert check_results.degree_contract_errors(
        "livejournal", {"max_degree", "avg_degree"}
    )


def test_graph_type_contract_marks_kcore_projection():
    facebook = check_results.GRAPH_TYPE_FILES["facebook"]
    livejournal = check_results.GRAPH_TYPE_FILES["livejournal"]
    assert facebook["results/facebook_summary.json"] == "undirected"
    assert livejournal["results/livejournal_summary.json"] == "directed"
    assert (
        livejournal["results/livejournal_e1_kcore_summary.json"]
        == "undirected_projection"
    )


def test_component_csv_totals_checks_reported_and_derived_sums():
    rows = [
        {
            "kind": "weak",
            "component_size": "3",
            "component_count": "2",
            "node_count": "6",
        },
        {
            "kind": "strong",
            "component_size": "2",
            "component_count": "1",
            "node_count": "2",
        },
    ]
    assert check_results.component_csv_totals(rows, "weak") == (6, 6, 1)
    broken = [dict(rows[0], node_count="5")]
    assert check_results.component_csv_totals(broken, "weak") == (5, 6, 1)


def test_component_sum_check_rejects_csv_mismatch(monkeypatch):
    summaries = {
        "results/facebook_components_summary.json": {
            "nodes": 1,
            "weak": {
                "component_size_sum": 1,
                "size_sum_matches_nodes": True,
            },
        },
        "results/livejournal_components_summary.json": {
            "nodes": 1,
            "weak": {
                "component_size_sum": 1,
                "size_sum_matches_nodes": True,
            },
        },
        "results/livejournal_e1_components_summary.json": {
            "nodes": 1,
            "weak": {
                "component_size_sum": 1,
                "size_sum_matches_nodes": True,
            },
            "strong": {
                "component_size_sum": 1,
                "size_sum_matches_nodes": True,
            },
        },
        "results/facebook_kcore_summary.json": {
            "nodes": 1,
            "core_number_sum_matches_nodes": True,
        },
        "results/livejournal_e1_kcore_summary.json": {
            "nodes": 1,
            "core_number_sum_matches_nodes": True,
        },
    }

    def component_rows(kind):
        return [{
            "kind": kind,
            "component_size": "1",
            "component_count": "1",
            "node_count": "1",
        }]

    csvs = {
        "results/facebook_components_sizes.csv": component_rows("weak"),
        "results/livejournal_components_sizes.csv": component_rows("weak"),
        "results/livejournal_e1_components_sizes.csv": (
            component_rows("weak") + component_rows("strong")
        ),
        "results/facebook_kcore_sizes.csv": [{"node_count": "1"}],
        "results/livejournal_e1_kcore_sizes.csv": [{"node_count": "1"}],
    }
    monkeypatch.setattr(
        check_results, "load_json", lambda path: summaries[path]
    )
    monkeypatch.setattr(
        check_results, "read_csv", lambda path: csvs[path]
    )

    passed, _ = check_results.check_component_sums()
    assert passed is True

    csvs["results/facebook_components_sizes.csv"][0]["node_count"] = "2"
    passed, detail = check_results.check_component_sums()
    assert passed is False
    assert "facebook_components_sizes.csv" in detail


def test_required_field_empty_check_keeps_zero_and_false():
    payload = {
        "none": None,
        "blank": "  ",
        "empty_list": [],
        "empty_dict": {},
        "nan": float("nan"),
        "zero": 0,
        "false": False,
    }
    fields = list(payload)
    assert check_results.find_missing_fields(payload, fields + ["absent"]) == [
        "absent"
    ]
    assert check_results.find_empty_fields(payload, fields) == [
        "none", "blank", "empty_list", "empty_dict", "nan",
    ]


def test_absolute_path_detector():
    assert check_results.find_absolute_paths("C:\\data\\edges")
    assert check_results.find_absolute_paths("/Users/demo/data")
    assert check_results.find_absolute_paths("D:/codex/bigdata/data")
    assert not check_results.find_absolute_paths("data/parquet/facebook/edges")


def test_page_completeness_reports_missing_files_strictly(tmp_path):
    page_files = {
        ("facebook", "总览"): ["results/facebook_summary.json"],
        ("livejournal", "度分布与 Top20"): [
            "results/livejournal_degree_summary.json",
        ],
    }
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "facebook_summary.json").write_text(
        "{}", encoding="utf-8"
    )
    missing = check_results.evaluate_page_completeness(tmp_path, page_files)
    assert len(missing) == 1
    assert "livejournal/度分布与 Top20" in missing[0]

    (tmp_path / "results" / "facebook_summary.json").unlink()
    missing = check_results.evaluate_page_completeness(tmp_path, page_files)
    assert len(missing) == 2
    assert any("facebook/总览" in item for item in missing)


def test_dashboard_source_scan_includes_root_app(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "app.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "dashboard_data.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "dashboard_ui.py").write_text("", encoding="utf-8")
    pages = tmp_path / "src" / "dashboard_pages"
    pages.mkdir()
    (pages / "data_ops.py").write_text("", encoding="utf-8")
    sources = check_results.dashboard_source_paths(tmp_path)
    assert tmp_path / "app.py" in sources
    assert tmp_path / "src" / "dashboard_data.py" in sources
    assert tmp_path / "src" / "dashboard_ui.py" in sources
    assert pages / "data_ops.py" in sources


def test_scope_markers_recognize_full_and_sample_ratios(tmp_path):
    assert check_results.scope_from_token("livejournal") == "full"
    assert check_results.scope_from_token("livejournal_e1") == "1%"
    assert check_results.scope_from_token("livejournal_e10") == "10%"
    assert check_results.scope_from_fraction(1.0) == "full"
    assert check_results.scope_from_fraction(0.01) == "1%"

    payload = {
        "datasets": {
            "details": {
                "facebook": {"scope": "full"},
                "livejournal_e1": {"scope": "sample"},
            }
        }
    }
    markers = check_results.json_scope_markers(payload, "coverage.json")
    assert {"full", "1%"} & markers

    csv_path = tmp_path / "sample_scale.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frac", "seconds"])
        writer.writeheader()
        writer.writerow({"frac": "0.01", "seconds": "1.0"})
        writer.writerow({"frac": "1.0", "seconds": "5.0"})
    assert check_results.csv_scope_markers(csv_path) == {"1%", "full"}


def test_missing_issue2_outputs_fail_strictly(tmp_path, monkeypatch):
    monkeypatch.setattr(check_results, "PROJECT_ROOT", tmp_path)
    passed, detail = check_results.check_issue2_completion()
    assert passed is False
    assert "缺少必交文件" in detail


def test_pagerank_group_stats_recompute_from_raw_runs():
    rows = [
        {"seconds": "10.0"},
        {"seconds": "12.0"},
        {"seconds": "14.0"},
    ]
    stats = check_results.pagerank_group_stats(rows)
    assert stats["repeats"] == 3
    assert stats["raw_seconds"] == [10.0, 12.0, 14.0]
    assert stats["median_seconds"] == 12.0
    assert stats["std_seconds"] == 1.63
    assert stats["iqr_seconds"] == 2.0


def test_pagerank_stats_contract_rejects_tampered_median():
    rows = [
        {"seconds": "10.0"},
        {"seconds": "12.0"},
        {"seconds": "14.0"},
    ]
    stats = check_results.pagerank_group_stats(rows)
    reported = dict(stats, median_seconds=10.0)
    assert check_results._matches_pagerank_stats(reported, stats) is False


def test_issue5_contract_lists_all_formal_outputs():
    for path in check_results.ISSUE5_FILES:
        if path.endswith(".json"):
            assert path in check_results.CURRENT_REQUIRED_RESULTS
            assert path in check_results.JSON_REQUIRED_FIELDS
        elif path.endswith(".csv"):
            assert path in check_results.CURRENT_REQUIRED_RESULTS
        elif path.endswith(".png"):
            assert path in check_results.CURRENT_REQUIRED_FIGURES


def test_missing_issue5_outputs_fail_strictly(tmp_path, monkeypatch):
    monkeypatch.setattr(check_results, "PROJECT_ROOT", tmp_path)
    passed, detail = check_results.check_issue5_completion()
    assert passed is False
    assert "Issue #5 缺少必交文件" in detail


def test_issue2_null_power_law_fails_instead_of_passing(tmp_path, monkeypatch):
    monkeypatch.setattr(check_results, "PROJECT_ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "figures").mkdir()

    summary = {
        "dataset": "livejournal",
        "graph_type": "directed",
        "sample_frac": 1.0,
        "scope": "full",
        "nodes": 10,
        "edges": 20,
        "avg_in_degree": 2.0,
        "avg_out_degree": 2.0,
        "max_in_degree": 5,
        "max_out_degree": 6,
        "in_degree_quantiles": {"p50": 1, "p90": 2, "p99": 3},
        "out_degree_quantiles": {"p50": 1, "p90": 2, "p99": 3},
        "head_ratio": 0.001,
        "head_node_count": 1,
        "head_edges": 1,
        "head_edge_share": 0.1,
        "share_method": "exact_top_k",
        "power_law_alpha": None,
        "power_law_xmin": 2.0,
        "power_law_ks": None,
        "power_law_method": "discrete_mle",
        "top20_overlap_count": 1,
        "in_out_asymmetry": "in/out differ",
    }
    (tmp_path / "results" / "livejournal_degree_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    (tmp_path / "results" / "livejournal_summary.json").write_text(
        json.dumps({"graph_type": "directed"}), encoding="utf-8"
    )
    for filename, header in (
        (
            "livejournal_degree_dist_in.csv",
            ["dataset", "degree", "node_count"],
        ),
        (
            "livejournal_degree_dist_out.csv",
            ["dataset", "degree", "node_count"],
        ),
        (
            "livejournal_top20.csv",
            ["dataset", "node_id", "out_degree"],
        ),
    ):
        with (tmp_path / "results" / filename).open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerow(["livejournal", 1, 2][: len(header)])
    (tmp_path / "figures" / "livejournal_degree_dist.png").write_bytes(b"png")

    passed, detail = check_results.check_issue2_completion()
    assert passed is False
    assert "power_law_alpha" in detail
    assert "power_law_ks" in detail

