# -*- coding: utf-8 -*-
"""Module 3 propagation tests and page smoke tests."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.network_lab import framework
from src.network_lab.framework import GraphInput
from src.network_lab.propagation import (
    STRATEGIES,
    NodeMetrics,
    build_prepared_graph,
    compute_cross_community_score,
    run_experiment,
    run_interactive_propagation,
    run_propagation,
    select_fixed_seed_sets,
    simulate_independent_cascade,
)
from src.validate_network_results import (
    validate_propagation_result,
    validate_results,
)


ROOT = Path(__file__).resolve().parent.parent


def _make_graph(tag: str, nodes, edges, *, directed: bool):
    node_values = np.asarray(sorted({int(value) for value in nodes}), dtype=np.int64)
    edge_frame = pd.DataFrame(list(edges), columns=["src", "dst"]).astype("int64")
    view = "directed" if directed else "undirected_projection"
    info = {
        "tag": tag,
        "dataset": tag.split("_", 1)[0],
        "view": view,
        "directed": bool(directed),
        "graph_type": view,
        "vertices": int(len(node_values)),
        "input_edge_rows": int(len(edge_frame)),
        "self_loops_removed": 0,
        "duplicate_edges_removed": 0,
        "edges": int(len(edge_frame)),
        "missing_endpoint_nodes_added": 0,
        "input_paths": [],
    }
    return build_prepared_graph(
        GraphInput(
            tag=tag,
            dataset=tag.split("_", 1)[0],
            view=view,
            directed=bool(directed),
            nodes=node_values,
            edges=edge_frame,
            input_info=info,
        )
    )


def _metrics(n_nodes: int, **overrides) -> NodeMetrics:
    base = {
        "degree_metric": "projected_degree",
        "degree_value": np.zeros(n_nodes, dtype=np.int64),
        "projected_degree": np.zeros(n_nodes, dtype=np.int64),
        "in_degree": None,
        "out_degree": None,
        "pagerank": np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64),
        "core_number": np.zeros(n_nodes, dtype=np.int64),
        "community_id": np.array(["c0"] * n_nodes, dtype=object),
        "cross_community_score": np.zeros(n_nodes, dtype=np.int64),
        "sources": {"test": "synthetic"},
    }
    base.update(overrides)
    return NodeMetrics(**base)


def _write_parquet(directory: Path, frame: pd.DataFrame) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / "part-00000.parquet", index=False)


def _write_fixture(
    tmp_path: Path,
    *,
    tag: str = "facebook",
    nodes=None,
    edges=None,
    pagerank=None,
    core_number=None,
    community_id=None,
):
    nodes = list(range(5)) if nodes is None else list(nodes)
    edges = [(0, 1), (0, 2), (0, 3), (0, 4)] if edges is None else list(edges)
    base = tag.split("_", 1)[0]
    directed = base == "livejournal"
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    _write_parquet(
        parquet_root / tag / "edges",
        pd.DataFrame(edges, columns=["src", "dst"]).astype("int64"),
    )
    _write_parquet(
        parquet_root / tag / "vertices",
        pd.DataFrame({"id": nodes}).astype("int64"),
    )
    summary = {
        "dataset": base,
        "tag": tag,
        "graph_type": "directed" if directed else "undirected",
        "sample_frac": 0.01 if base == "livejournal" else 1.0,
        "sample_mode": "edge" if base == "livejournal" else None,
        "nodes": len(nodes),
        "edges": len(edges),
    }
    (results_root / f"{tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )

    n = len(nodes)
    pagerank = (
        np.full(n, 1.0 / n, dtype=np.float64)
        if pagerank is None
        else np.asarray(pagerank, dtype=np.float64)
    )
    core_number = (
        np.zeros(n, dtype=np.int64)
        if core_number is None
        else np.asarray(core_number, dtype=np.int64)
    )
    community_id = (
        ["c0"] * n
        if community_id is None
        else [str(value) for value in community_id]
    )
    ads = parquet_root / tag / "ads"
    _write_parquet(
        ads / "pagerank_scores",
        pd.DataFrame({"node_id": nodes, "score": pagerank}),
    )
    _write_parquet(
        ads / "core_assignments",
        pd.DataFrame({"node_id": nodes, "core_number": core_number}),
    )
    algorithm = "louvain" if base == "facebook" else "lpa"
    _write_parquet(
        ads / "community_assignments" / f"algorithm={algorithm}",
        pd.DataFrame({"node_id": nodes, "group_id": community_id}),
    )
    return parquet_root, results_root


def test_single_edge_probability_one_and_zero():
    graph = _make_graph("livejournal_e1", [0, 1], [(0, 1)], directed=True)
    draws = np.array([0.8], dtype=float)

    active_one, curve, rounds, reason = simulate_independent_cascade(
        graph, [0], probability=1.0, max_rounds=5, edge_draws=draws
    )
    assert sum(active_one) == 2
    assert [point["cumulative_nodes"] for point in curve] == [1, 2]
    assert rounds == 1
    assert reason == "all_nodes_reached"

    active_zero, curve, rounds, reason = simulate_independent_cascade(
        graph, [0], probability=0.0, max_rounds=5, edge_draws=draws
    )
    assert sum(active_zero) == 1
    assert [point["cumulative_nodes"] for point in curve] == [1]
    assert rounds == 0
    assert reason == "no_new_nodes"


def test_star_graph_waits_one_round_before_new_nodes_propagate():
    graph = _make_graph(
        "facebook",
        list(range(5)),
        [(0, 1), (0, 2), (0, 3), (0, 4)],
        directed=False,
    )
    draws = np.zeros(len(graph.arc_src), dtype=float)

    _, center_curve, _, _ = simulate_independent_cascade(
        graph, [0], probability=1.0, max_rounds=5, edge_draws=draws
    )
    _, leaf_curve, _, _ = simulate_independent_cascade(
        graph, [1], probability=1.0, max_rounds=5, edge_draws=draws
    )

    assert [point["cumulative_nodes"] for point in center_curve] == [1, 5]
    assert [point["cumulative_nodes"] for point in leaf_curve] == [1, 2, 5]
    assert [point["new_nodes"] for point in leaf_curve] == [1, 1, 3]


def test_directed_follow_edge_cannot_propagate_backwards():
    graph = _make_graph("livejournal_e1", [1, 2], [(1, 2)], directed=True)
    draws = np.zeros(len(graph.arc_src), dtype=float)

    active, curve, rounds, _ = simulate_independent_cascade(
        graph, [1], probability=1.0, max_rounds=5, edge_draws=draws
    )
    assert list(active) == [0, 1]
    assert curve[-1]["cumulative_nodes"] == 1
    assert rounds == 0

    active, curve, _, _ = simulate_independent_cascade(
        graph, [0], probability=1.0, max_rounds=5, edge_draws=draws
    )
    assert list(active) == [1, 1]
    assert curve[-1]["cumulative_nodes"] == 2


def test_two_communities_and_cross_community_seed_tie_break():
    nodes = list(range(8))
    edges = [
        (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (3, 4),
        (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7),
    ]
    graph = _make_graph("facebook", nodes, edges, directed=False)
    community = np.array(["A"] * 4 + ["B"] * 4, dtype=object)
    scores = compute_cross_community_score(graph, community)
    assert scores[3] == 1 and scores[4] == 1
    assert int(scores[0]) == 0 and int(scores[5]) == 0

    metrics = _metrics(
        8,
        degree_value=graph.projected_degree,
        projected_degree=graph.projected_degree,
        pagerank=np.arange(8, dtype=float),
        core_number=np.arange(8, dtype=np.int64),
        community_id=community,
        cross_community_score=scores,
    )
    seeds = select_fixed_seed_sets(graph, metrics, 1)
    assert seeds["cross_community"].tolist() == [3]
    assert seeds["degree"].tolist() == [3]
    assert seeds["pagerank"].tolist() == [7]
    assert seeds["kcore"].tolist() == [7]

    tied = _metrics(8, pagerank=np.ones(8), core_number=np.ones(8, dtype=np.int64))
    tied_seeds = select_fixed_seed_sets(graph, tied, 3)
    assert tied_seeds["pagerank"].tolist() == [0, 1, 2]
    assert tied_seeds["kcore"].tolist() == [0, 1, 2]


def test_five_strategies_same_seed_count_common_random_and_reproducible():
    graph = _make_graph(
        "facebook",
        list(range(6)),
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
        directed=False,
    )
    metrics = _metrics(6)
    first = run_experiment(
        graph,
        metrics,
        probability=0.5,
        seed_count=2,
        repeats=4,
        max_rounds=5,
        base_seed=7,
    )
    second = run_experiment(
        graph,
        metrics,
        probability=0.5,
        seed_count=2,
        repeats=4,
        max_rounds=5,
        base_seed=7,
    )

    pd.testing.assert_frame_equal(first.runs, second.runs)
    pd.testing.assert_frame_equal(first.curves, second.curves)
    assert all(first.checks.values())
    assert len(first.runs) == 20
    assert (first.runs["seed_count"] == 2).all()
    assert set(first.runs["strategy"]) == set(STRATEGIES)

    pivoted = first.runs.pivot(
        index="replicate", columns="strategy", values="final_covered"
    )
    for strategy in ("degree", "pagerank", "kcore", "cross_community"):
        assert (pivoted[strategy] == pivoted["degree"]).all()
    assert first.seeds[first.seeds["strategy"] == "random"]["seed_set"].nunique() == 4
    assert abs(float(first.wins["wins"].sum()) - 4.0) < 1e-9
    diagonal = first.overlap[first.overlap["strategy_a"] == first.overlap["strategy_b"]]
    assert np.allclose(diagonal["mean_jaccard"].to_numpy(), 1.0)


def test_target_rounds_show_not_reached_when_probability_zero():
    graph = _make_graph(
        "facebook", [0, 1, 2, 3], [(0, 1), (1, 2), (2, 3)], directed=False
    )
    output = run_experiment(
        graph,
        _metrics(4),
        probability=0.0,
        seed_count=1,
        repeats=3,
        max_rounds=4,
        base_seed=42,
    )
    thirty = output.targets[
        (output.targets["strategy"] == "degree")
        & (output.targets["target_percent"] == 30)
    ].iloc[0]
    assert thirty["status"] == "not_reached"
    assert int(thirty["reached_runs"]) == 0
    assert pd.isna(thirty["mean_rounds"])

    from src.dashboard_pages import propagation as page

    table = page.build_target_table(output.targets)
    assert (table["平均轮次"] == "未达到").any()


def test_end_to_end_result_contract_and_validator(tmp_path):
    parquet_root, results_root = _write_fixture(tmp_path)
    summary_path, payload = run_propagation(
        "facebook",
        probability=0.5,
        seed_count=2,
        repeats=3,
        max_rounds=5,
        base_seed=11,
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )

    assert summary_path.is_file()
    framework.validate_result_envelope(payload)
    assert payload["module"] == "propagation"
    assert payload["dataset"] == "facebook"
    assert payload["scope"]["graph_scope"] == "full"
    assert payload["parameters"]["run_kind"] == "official"
    assert payload["parameters"]["official_result"] is True
    assert payload["parameters"]["graph_view"] == "undirected_projection"
    assert payload["input"]["graph_view"] == "undirected_projection"
    assert payload["result"]["run_kind"] == "official"
    assert payload["result"]["official_result"] is True
    assert payload["result"]["not_real_history"] is True
    assert payload["result"]["label"] == "独立级联传播模拟"
    assert all(payload["result"]["checks"].values())
    assert len(payload["result"]["strategies"]) == 5

    expected_suffixes = (
        "strategies", "curves", "runs", "run_curves", "targets", "overlap", "wins", "seeds"
    )
    for suffix in expected_suffixes:
        assert (results_root / "propagation" / f"facebook_{suffix}.csv").is_file()
        relative = payload["result"]["files"][suffix]
        assert (tmp_path / relative).is_file()

    text = summary_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert "NaN" not in text and "Infinity" not in text

    runs = pd.read_csv(results_root / "propagation" / "facebook_runs.csv")
    curves = pd.read_csv(results_root / "propagation" / "facebook_run_curves.csv")
    assert len(runs) == 15
    assert (runs["seed_count"] == 2).all()
    for (_, _), group in curves.groupby(["strategy", "replicate"]):
        ordered = group.sort_values("round")
        assert ordered["cumulative_nodes"].is_monotonic_increasing
        assert int(ordered.iloc[0]["cumulative_nodes"]) == 2

    errors, payloads = validate_results(results_root)
    assert errors == []
    assert any(item["module"] == "propagation" for item in payloads)

    broken = copy.deepcopy(payload)
    broken["result"]["checks"]["all_runs_saved"] = False
    broken["parameters"]["repeats"] = 1
    broken_errors = validate_propagation_result(broken, results_root)
    assert any("all_runs_saved" in error for error in broken_errors)
    assert any("repeats" in error for error in broken_errors)


def test_missing_metric_asset_fails_closed(tmp_path):
    parquet_root, results_root = _write_fixture(tmp_path)
    shutil.rmtree(parquet_root / "facebook" / "ads" / "pagerank_scores")
    with pytest.raises(FileNotFoundError, match="pagerank_scores"):
        run_propagation(
            "facebook",
            probability=0.5,
            seed_count=2,
            repeats=3,
            max_rounds=4,
            base_seed=42,
            data_root=parquet_root,
            results_root=results_root,
        )
    assert not (results_root / "propagation").exists()


def test_propagation_page_renders_badge_tabs_and_metrics(tmp_path):
    from streamlit.testing.v1 import AppTest

    parquet_root, results_root = _write_fixture(tmp_path)
    run_propagation(
        "facebook",
        probability=0.5,
        seed_count=2,
        repeats=3,
        max_rounds=5,
        base_seed=11,
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages import propagation as page\n"
        "page.RESULTS_ROOT = Path(%r)\n"
        "page.render('facebook')\n"
    ) % (str(ROOT), str(results_root))
    app = AppTest.from_string(script, default_timeout=60).run()

    assert not app.exception
    assert any("独立级联传播模拟" in item.value for item in app.subheader)
    warning_text = " ".join(item.value for item in app.warning)
    assert "不是平台真实历史转发" in warning_text
    view_options = {"传播曲线", "最终覆盖", "目标轮次", "种子效率", "覆盖重叠", "种子明细"}
    assert any(set(item.options) == view_options for item in app.radio)
    labels = {metric.label for metric in app.metric}
    assert {"种子数量 K", "传播概率 p", "重复次数", "最大轮次", "策略数量"} <= labels

    view_radio = next(item for item in app.radio if item.label == "展示视图")
    view_radio.set_value("种子明细")
    app.run()
    assert not app.exception
    assert any(item.label == "选择策略" for item in app.radio)
    assert len(app.dataframe) >= 1


def test_page_builders_have_five_curves_heatmap_and_seed_details(tmp_path):
    from src.dashboard_pages import propagation as page

    parquet_root, results_root = _write_fixture(tmp_path)
    run_propagation(
        "facebook",
        probability=0.5,
        seed_count=2,
        repeats=3,
        max_rounds=5,
        base_seed=11,
        data_root=parquet_root,
        results_root=results_root,
    )
    curves = page.load_result_csv("facebook", "curves", root=results_root)
    strategies = page.load_result_csv("facebook", "strategies", root=results_root)
    overlap = page.load_result_csv("facebook", "overlap", root=results_root)
    seeds = page.load_result_csv("facebook", "seeds", root=results_root)

    coverage_fig = page.build_coverage_figure(curves)
    assert len(coverage_fig.data) == 5
    assert {trace.name for trace in coverage_fig.data} == {
        "度数最高", "PageRank 最高", "k-core 最高", "跨社区连接最高", "随机种子"
    }
    assert page.build_final_coverage_figure(strategies).data[0].type == "bar"
    assert page.build_seed_efficiency_figure(strategies).data[0].type == "bar"

    heatmap = page.build_overlap_heatmap(overlap)
    assert heatmap.data[0].type == "heatmap"
    z = np.asarray(heatmap.data[0].z, dtype=float)
    assert np.allclose(np.diag(z), 1.0)

    details = page._seed_detail_table(seeds, "pagerank", "fixed", "projected_degree")
    assert len(details) == 2
    assert {"排名", "节点 ID", "社区", "无向度", "PageRank", "核心数"} <= set(details.columns)


def test_interactive_run_is_ephemeral_and_marked_non_official(tmp_path):
    parquet_root, results_root = _write_fixture(tmp_path)
    run_propagation(
        "facebook",
        probability=0.5,
        seed_count=2,
        repeats=3,
        max_rounds=5,
        base_seed=11,
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    official_path = results_root / "propagation" / "facebook_summary.json"
    official_before = official_path.read_text(encoding="utf-8")
    result = run_interactive_propagation(
        "facebook",
        probability=0.4,
        seed_count=2,
        repeats=4,
        max_rounds=5,
        base_seed=99,
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T01:00:00+00:00",
    )
    framework.validate_result_envelope(result.summary)
    assert result.summary["parameters"]["run_kind"] == "interactive"
    assert result.summary["parameters"]["official_result"] is False
    assert result.summary["parameters"]["persistence"] == "session_memory_only"
    assert result.summary["result"]["official_result"] is False
    assert result.summary["result"]["files"] == {}
    assert official_path.read_text(encoding="utf-8") == official_before


def test_propagation_page_run_form_recomputes_isolated_results(tmp_path):
    from streamlit.testing.v1 import AppTest

    parquet_root, results_root = _write_fixture(tmp_path)
    run_propagation(
        "facebook",
        probability=0.5,
        seed_count=2,
        repeats=3,
        max_rounds=5,
        base_seed=11,
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, %r)\n"
        "os.environ['BIGDATA_PROPAGATION_DATA_ROOT'] = %r\n"
        "from src.dashboard_pages import propagation as page\n"
        "page.RESULTS_ROOT = Path(%r)\n"
        "page.render('facebook')\n"
    ) % (str(ROOT), str(parquet_root), str(results_root))
    official_path = results_root / "propagation" / "facebook_summary.json"
    official_before = official_path.read_text(encoding="utf-8")
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception

    repeats_input = next(item for item in app.number_input if item.label == "重复次数")
    repeats_input.set_value(4)
    app.button[0].click().run()

    assert not app.exception
    assert official_path.read_text(encoding="utf-8") == official_before
    loaded = framework.load_module_summary(
        module="propagation", tag="facebook", root=results_root
    )
    assert loaded is not None
    assert loaded["parameters"]["repeats"] == 3
    assert loaded["parameters"]["run_kind"] == "official"
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["重复次数"] == "4"
    info_text = " ".join(item.value for item in app.info)
    assert "交互重跑" in info_text and "不覆盖" in info_text
    assert any("交互临时结果" in item.value for item in app.caption)
