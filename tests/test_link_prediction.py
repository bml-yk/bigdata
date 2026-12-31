# -*- coding: utf-8 -*-
"""模块 5 链路预测：手算小图、无泄漏边界、结果契约与页面测试。"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.network_lab import framework  # noqa: E402
from src.network_lab.framework import GraphInput  # noqa: E402
from src.network_lab.link_prediction import (  # noqa: E402
    ALGORITHM_ORDER,
    ExperimentConfig,
    InsufficientCandidatePairs,
    LocalFeatureIndex,
    PPRModel,
    _ranked_frame,
    build_candidate_set,
    build_ppr_model,
    build_recommendation_examples,
    compute_auc,
    evaluate_score_frame,
    run_link_prediction,
    sample_hard_negative_pairs,
    sample_negative_pairs,
    score_local_features,
    score_personalized_pagerank,
    split_train_validation,
    validate_link_prediction_result,
)


def _graph_input(tag: str, nodes, edges, *, directed: bool) -> GraphInput:
    node_values = np.asarray(sorted({int(value) for value in nodes}), dtype=np.int64)
    edge_frame = pd.DataFrame(list(edges), columns=["src", "dst"]).astype("int64")
    info = {
        "tag": tag,
        "dataset": tag.split("_", 1)[0],
        "view": "directed" if directed else "undirected_projection",
        "directed": bool(directed),
        "graph_type": "directed" if directed else "undirected_projection",
        "vertices": int(len(node_values)),
        "input_edge_rows": int(len(edge_frame)),
        "self_loops_removed": 0,
        "duplicate_edges_removed": 0,
        "edges": int(len(edge_frame)),
        "missing_endpoint_nodes_added": 0,
        "input_paths": [],
    }
    return GraphInput(
        tag=tag,
        dataset=tag.split("_", 1)[0],
        view=info["view"],
        directed=bool(directed),
        nodes=node_values,
        edges=edge_frame,
        input_info=info,
    )


def _hand_graph():
    edges = pd.DataFrame(
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (4, 1),
            (4, 2),
            (4, 3),
            (2, 5),
            (3, 5),
            (3, 6),
        ],
        columns=["src", "dst"],
    )
    nodes = np.arange(7, dtype=np.int64)
    return LocalFeatureIndex(edges, nodes, directed=False)


def _write_fixture(tmp_path: Path, tag: str = "facebook"):
    base = tag.split("_", 1)[0]
    directed = base == "livejournal"
    nodes = list(range(12))
    edges = [
        (0, 1), (1, 2), (2, 0),
        (1, 3), (3, 4), (4, 1),
        (2, 5), (5, 6), (6, 2),
        (4, 7), (7, 8), (8, 4),
        (5, 8), (8, 9), (9, 10), (10, 11), (11, 9),
        (0, 6), (3, 9), (2, 7),
    ]
    parquet_root = tmp_path / "data" / "parquet"
    results_root = tmp_path / "results"
    edge_dir = parquet_root / tag / "edges"
    vertex_dir = parquet_root / tag / "vertices"
    edge_dir.mkdir(parents=True)
    vertex_dir.mkdir(parents=True)
    pd.DataFrame(edges, columns=["src", "dst"]).astype("int64").to_parquet(
        edge_dir / "part-00000.parquet", index=False
    )
    pd.DataFrame({"id": nodes}).astype("int64").to_parquet(
        vertex_dir / "part-00000.parquet", index=False
    )
    results_root.mkdir(parents=True)
    summary = {
        "dataset": base,
        "tag": tag,
        "graph_type": "directed" if directed else "undirected",
        "sample_frac": 0.01 if directed else 1.0,
        "sample_mode": "edge" if directed else None,
        "nodes": len(nodes),
        "edges": len(edges),
    }
    (results_root / f"{tag}_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    return parquet_root, results_root


def _small_config() -> ExperimentConfig:
    return ExperimentConfig(
        validation_fraction=0.20,
        negative_ratio=1.0,
        max_evaluated_positives=3,
        k_values=(2, 3),
        example_k=2,
        split_seed=7,
        candidate_seed=11,
        negative_seed=13,
        ppr_damping=0.85,
        ppr_tolerance=1e-10,
        ppr_max_iter=50,
    )


def test_hand_computed_local_features_are_exact():
    index = _hand_graph()
    features = index.explain(0, 4)
    assert features["common_neighbors"] == [1, 2, 3]
    assert features["common_neighbors_count"] == 3
    assert features["union_size"] == 3
    assert features["jaccard"] == pytest.approx(1.0)
    # 1、2、3 的训练支撑度分别为 2、3、4
    expected_aa = 1 / math.log(2) + 1 / math.log(3) + 1 / math.log(4)
    expected_ra = 1 / 2 + 1 / 3 + 1 / 4
    assert features["adamic_adar"] == pytest.approx(expected_aa)
    assert features["resource_allocation"] == pytest.approx(expected_ra)
    contributions = {item["intermediate"]: item for item in features["contributions"]}
    assert contributions[1]["training_support_degree"] == 2
    assert contributions[2]["adamic_adar_weight"] == pytest.approx(1 / math.log(3))
    assert contributions[3]["resource_allocation_weight"] == pytest.approx(0.25)


def test_directed_features_follow_source_to_target_without_reverse_mirror():
    edges = pd.DataFrame([(0, 1), (1, 2), (2, 3)], columns=["src", "dst"])
    index = LocalFeatureIndex(edges, np.arange(4), directed=True)

    forward = index.explain(0, 2)
    backward = index.explain(2, 0)
    direct_reverse = index.explain(1, 0)

    assert forward["common_neighbors"] == [1]
    assert forward["common_neighbors_count"] == 1
    assert forward["jaccard"] == pytest.approx(1.0)
    assert backward["common_neighbors_count"] == 0
    assert backward["jaccard"] == 0.0
    assert direct_reverse["common_neighbors_count"] == 0


def test_two_identical_triangles_have_symmetric_zero_cross_signal():
    edges = pd.DataFrame(
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
        columns=["src", "dst"],
    )
    nodes = np.arange(6)
    index = LocalFeatureIndex(edges, nodes, directed=False)
    candidates = pd.DataFrame(
        [
            {
                "candidate_id": "facebook:0:3",
                "dataset": "facebook",
                "tag": "facebook",
                "src": 0,
                "dst": 3,
                "label": 1,
            }
        ]
    )
    scored = score_local_features(index, candidates)
    assert len(scored) == 1
    assert scored.iloc[0]["common_neighbors"] == 0
    assert scored.iloc[0]["jaccard"] == 0.0
    assert scored.iloc[0]["adamic_adar"] == 0.0
    assert scored.iloc[0]["resource_allocation"] == 0.0


def test_validation_edge_is_removed_and_score_changes():
    nodes = np.arange(5)
    train_only = pd.DataFrame(
        [(0, 1), (1, 2), (2, 3), (3, 4)], columns=["src", "dst"]
    )
    leaked = pd.concat(
        [train_only, pd.DataFrame([(0, 2)], columns=["src", "dst"])],
        ignore_index=True,
    )
    candidate = pd.DataFrame(
        [
            {
                "candidate_id": "facebook:0:2",
                "dataset": "facebook",
                "tag": "facebook",
                "src": 0,
                "dst": 2,
                "label": 1,
            }
        ]
    )
    clean_features = score_local_features(
        LocalFeatureIndex(train_only, nodes, directed=False), candidate
    ).iloc[0]
    leaked_features = score_local_features(
        LocalFeatureIndex(leaked, nodes, directed=False), candidate
    ).iloc[0]
    assert clean_features["jaccard"] == pytest.approx(0.5)
    assert leaked_features["jaccard"] == pytest.approx(0.25)

    clean_model = build_ppr_model(
        train_only, nodes, directed=False, damping=0.85, tolerance=1e-12, max_iter=100
    )
    leaked_model = build_ppr_model(
        leaked, nodes, directed=False, damping=0.85, tolerance=1e-12, max_iter=100
    )
    clean_ppr = score_personalized_pagerank(clean_model, candidate).iloc[0]
    leaked_ppr = score_personalized_pagerank(leaked_model, candidate).iloc[0]
    assert clean_ppr["personalized_pagerank"] < leaked_ppr["personalized_pagerank"]
    assert clean_ppr["ppr_probability_mass"] == pytest.approx(1.0, abs=1e-10)


def test_split_is_deterministic_disjoint_and_removes_validation_edges():
    edges = pd.DataFrame(
        [(index, index + 1) for index in range(10)], columns=["src", "dst"]
    )
    first_train, first_val = split_train_validation(
        edges, directed=False, validation_fraction=0.3, seed=42
    )
    second_train, second_val = split_train_validation(
        edges, directed=False, validation_fraction=0.3, seed=42
    )
    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_val, second_val)
    assert len(first_val) == 3 and len(first_train) == 7
    train_pairs = set(map(tuple, first_train.to_numpy()))
    val_pairs = set(map(tuple, first_val.to_numpy()))
    assert train_pairs.isdisjoint(val_pairs)
    assert train_pairs | val_pairs == set(map(tuple, edges.to_numpy()))


def test_negative_sampling_excludes_original_edges_and_is_reproducible():
    nodes = np.arange(8)
    original = pd.DataFrame([(0, 1), (2, 3), (4, 5)], columns=["src", "dst"])
    first = sample_negative_pairs(
        nodes, original, directed=True, count=12, seed=99
    )
    second = sample_negative_pairs(
        nodes, original, directed=True, count=12, seed=99
    )
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 12
    assert not first.duplicated(["src", "dst"]).any()
    assert not ((first["src"] == first["dst"]).any())
    original_pairs = set(map(tuple, original.to_numpy()))
    assert set(map(tuple, first.to_numpy())).isdisjoint(original_pairs)


def test_complete_small_graph_fails_when_no_negative_pair_exists():
    nodes = np.arange(4)
    complete = pd.DataFrame(
        [(u, v) for u in range(4) for v in range(u + 1, 4)],
        columns=["src", "dst"],
    )
    with pytest.raises(InsufficientCandidatePairs):
        sample_negative_pairs(nodes, complete, directed=False, count=1, seed=1)


def test_candidate_set_has_no_train_validation_or_negative_overlap():
    graph = _graph_input(
        "facebook",
        np.arange(12),
        [
            (0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 1),
            (2, 5), (5, 6), (6, 2), (4, 7), (7, 8), (8, 4),
            (5, 8), (8, 9), (9, 10), (10, 11), (11, 9), (0, 6),
            (3, 9), (2, 7),
        ],
        directed=False,
    )
    config = _small_config()
    first = build_candidate_set(graph, config)
    second = build_candidate_set(graph, config)
    pd.testing.assert_frame_equal(first.candidates, second.candidates)
    assert first.candidates["candidate_id"].is_unique
    assert set(first.candidates["label"]) == {0, 1}
    assert len(first.positives) == 3
    assert len(first.random_negatives) == 3
    assert len(first.hard_negatives) == 3
    assert len(first.negatives) == 6

    train_pairs = set(map(tuple, first.train_edges.to_numpy()))
    validation_pairs = set(map(tuple, first.validation_edges.to_numpy()))
    original_pairs = set(map(tuple, first.original_edges.to_numpy()))
    positive_pairs = set(map(tuple, first.positives[["src", "dst"]].to_numpy()))
    negative_pairs = set(map(tuple, first.negatives[["src", "dst"]].to_numpy()))
    assert train_pairs.isdisjoint(validation_pairs)
    assert positive_pairs <= validation_pairs
    assert negative_pairs.isdisjoint(original_pairs)
    assert negative_pairs.isdisjoint(positive_pairs)
    assert set(first.hard_negatives["negative_type"]) <= {
        "hard_two_hop",
        "hard_degree_stratum",
    }
    assert set(first.random_negatives["negative_type"]) == {"random"}
    assert (
        first.candidates[["candidate_id"]].assign(key=first.candidates["candidate_id"])
        .duplicated("candidate_id")
        .sum()
        == 0
    )


def test_ppr_mass_is_normalized_and_directed_walk_has_no_backward_leak():
    nodes = np.arange(3)
    directed_edges = pd.DataFrame([(0, 1), (1, 2)], columns=["src", "dst"])
    model = build_ppr_model(
        directed_edges,
        nodes,
        directed=True,
        damping=0.85,
        tolerance=1e-8,
        max_iter=200,
    )
    scores_0, iterations_0, converged_0, _delta = model.personalized_scores(0)
    assert scores_0.sum() == pytest.approx(1.0, abs=1e-10)
    assert scores_0[2] > 0.0
    scores_2, _iters, _converged, _delta = model.personalized_scores(2)
    assert scores_2[0] == pytest.approx(0.0, abs=1e-15)
    assert scores_2[2] > scores_2[0]
    assert iterations_0 <= 200 and converged_0 is True


def test_auc_extreme_cases_and_ties():
    assert compute_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0)
    assert compute_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0)
    assert compute_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert compute_auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert compute_auc([1, 0, 1, 0], [0.9, 0.5, 0.4, 0.1]) == pytest.approx(0.75)


def test_equal_scores_are_ranked_by_src_then_dst():
    frame = pd.DataFrame(
        {
            "candidate_id": ["g:3:1", "g:1:4", "g:1:2"],
            "dataset": ["g", "g", "g"],
            "tag": ["g", "g", "g"],
            "src": [3, 1, 1],
            "dst": [1, 4, 2],
            "label": [0, 1, 0],
            "common_neighbors": [0, 0, 0],
            "jaccard": [0, 0, 0],
            "adamic_adar": [0, 0, 0],
            "resource_allocation": [0, 0, 0],
            "personalized_pagerank": [0, 0, 0],
        }
    )
    ranked = _ranked_frame(frame, "common_neighbors")
    assert list(ranked["candidate_id"]) == ["g:1:2", "g:1:4", "g:3:1"]


def test_end_to_end_contract_metrics_files_and_validator(tmp_path):
    parquet_root, results_root = _write_fixture(tmp_path)
    summary_path, payload = run_link_prediction(
        "facebook",
        config=_small_config(),
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    framework.validate_result_envelope(payload)
    assert summary_path.is_file()
    assert payload["module"] == "link_prediction"
    assert payload["result"]["label"] == "拓扑留出关系预测实验"
    assert payload["result"]["not_future_prediction"] is True
    assert payload["result"]["evaluation_scope"] == "sampled_candidate_set"
    assert payload["result"]["metric_aggregation"] == (
        "mean_std_min_max_across_independent_replicates"
    )
    assert [item["algorithm"] for item in payload["result"]["algorithms"]] == list(
        ALGORITHM_ORDER
    )
    assert all(payload["result"]["checks"].values())
    summary = payload["result"]["candidate_summary"]
    assert summary["train_edges"] + summary["validation_positive_edges_total"] == 20
    assert summary["evaluated_positive_candidates"] == 3
    assert summary["random_negative_candidates"] == 3
    assert summary["hard_negative_candidates"] == 3
    assert summary["negative_candidates"] == 6
    assert summary["candidate_total"] == 9
    assert summary["replicates"] == 3
    assert summary["candidate_total_across_replicates"] == 27
    assert set(payload["result"]["evaluation_subsets"]) == {
        "overall", "random_negative", "hard_negative"
    }
    assert "ppr_diagnostics" in payload["result"]
    assert "converged_subset_metrics" in payload["result"]["ppr_diagnostics"]

    output_dir = results_root / "link_prediction"
    for kind in (
        "summary.json", "metrics.csv", "scores.csv",
        "examples.csv", "explanations.csv",
    ):
        assert (output_dir / f"facebook_{kind}").is_file()
    metrics = pd.read_csv(output_dir / "facebook_metrics.csv", encoding="utf-8-sig")
    scores = pd.read_csv(output_dir / "facebook_scores.csv", encoding="utf-8-sig")
    examples = pd.read_csv(output_dir / "facebook_examples.csv", encoding="utf-8-sig")
    assert len(metrics) == 45
    assert set(metrics["algorithm"]) == set(ALGORITHM_ORDER)
    assert set(metrics["evaluation_subset"]) == {
        "overall", "random_negative", "hard_negative"
    }
    assert (metrics[metrics["evaluation_subset"] == "overall"]["candidate_total"] == 9).all()
    assert len(scores) == 27
    assert len(examples) == 10
    assert {"precision_at_2", "recall_at_2", "precision_at_3", "recall_at_3"} <= set(
        metrics.columns
    )
    assert "personalized_pagerank" in scores.columns
    text = summary_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert "NaN" not in text and "Infinity" not in text
    assert validate_link_prediction_result(payload, results_root) == []

    broken = copy.deepcopy(payload)
    broken["result"]["algorithms"].pop()
    broken["result"]["checks"]["validation_edges_removed_from_training"] = False
    errors = validate_link_prediction_result(broken, results_root)
    assert any("五种算法" in error for error in errors)
    assert any("checks.validation_edges_removed_from_training" in error for error in errors)


def test_missing_input_fails_without_writing_partial_result(tmp_path):
    results_root = tmp_path / "results"
    with pytest.raises(FileNotFoundError):
        run_link_prediction(
            "facebook",
            config=_small_config(),
            data_root=tmp_path / "missing-parquet",
            results_root=results_root,
        )
    assert not (results_root / "link_prediction").exists()


def test_end_to_end_directed_fixture_marks_sampling_and_direction(tmp_path):
    parquet_root, results_root = _write_fixture(tmp_path, tag="livejournal_e1")
    _summary_path, payload = run_link_prediction(
        "livejournal_e1",
        config=_small_config(),
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    framework.validate_result_envelope(payload)
    assert payload["dataset"] == "livejournal"
    assert payload["scope"]["graph_scope"] == "sample"
    assert payload["scope"]["graph_type"] == "directed"
    assert payload["parameters"]["directed"] is True
    limitations = " ".join(payload["limitations"])
    assert "1% 边抽样" in limitations
    assert "src→dst" in limitations
    assert validate_link_prediction_result(payload, results_root) == []


def test_link_prediction_page_renders_results_and_interactions(tmp_path):
    from streamlit.testing.v1 import AppTest

    parquet_root, results_root = _write_fixture(tmp_path)
    run_link_prediction(
        "facebook",
        config=_small_config(),
        data_root=parquet_root,
        results_root=results_root,
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, %r)\n"
        "from src import dashboard_ui as ui\n"
        "from src.dashboard_pages import link_prediction as page\n"
        "ui.set_formal_mode(True)\n"
        "page.LINK_PREDICTION_DIR = Path(%r)\n"
        "page.render('facebook')\n"
    ) % (str(ROOT), str(results_root / "link_prediction"))
    app = AppTest.from_string(script, default_timeout=60).run()

    assert not app.exception
    assert any("拓扑留出关系预测实验" in item.value for item in app.subheader)
    warning = " ".join(item.value for item in app.warning)
    assert "不是对真实未来关系的预测" in warning
    labels = {metric.label for metric in app.metric}
    assert {
        "清洗后原图边",
        "每组训练边",
        "每组候选正边",
        "每组随机/困难负样本",
        "全部重复候选观测",
    } <= labels
    assert any(item.label == "评测候选集合" for item in app.selectbox)
    assert any(item.label == "选择算法" for item in app.selectbox)
    assert any(item.label == "点击查看关系原因" for item in app.selectbox)
    assert len(app.dataframe) >= 2

    algorithm = next(item for item in app.selectbox if item.label == "选择算法")
    algorithm.set_value("resource_allocation")
    app.run()
    assert not app.exception
    assert any(item.label == "点击查看关系原因" for item in app.selectbox)


def test_link_prediction_page_empty_state_formal_and_debug(tmp_path):
    from streamlit.testing.v1 import AppTest

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, %r)\n"
        "from src import dashboard_ui as ui\n"
        "from src.dashboard_pages import link_prediction as page\n"
        "ui.set_formal_mode(%r)\n"
        "page.LINK_PREDICTION_DIR = Path(%r)\n"
        "page.render('facebook')\n"
    )
    formal = AppTest.from_string(
        script % (str(ROOT), True, str(tmp_path / "missing")),
        default_timeout=60,
    ).run()
    assert not formal.exception
    assert "暂无结果" not in [item.value for item in formal.info]

    debug = AppTest.from_string(
        script % (str(ROOT), False, str(tmp_path / "missing")),
        default_timeout=60,
    ).run()
    assert not debug.exception
    assert "暂无结果" in [item.value for item in debug.info]
    assert any("link_prediction" in item.value for item in debug.caption)
