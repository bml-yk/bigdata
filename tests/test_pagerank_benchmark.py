# -*- coding: utf-8 -*-
"""PR-6 PageRank 性能实验的离线统计与校验测试。"""
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

spec = importlib.util.spec_from_file_location(
    "pagerank_benchmark", SRC / "05_scale_test.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def make_rows(master, fracs, partitions, seconds):
    rows = []
    parallelism = bench.master_parallelism(master)
    for frac in fracs:
        for run_no, value in enumerate(seconds[str(frac)], start=1):
            edges = int(round(68_993_773 * frac))
            rows.append({
                "experiment": "scale",
                "dataset": "livejournal",
                "scope": "full" if frac >= 1 else "sample",
                "master": master,
                "parallelism": parallelism,
                "shuffle_partitions": partitions,
                "max_iter": 3,
                "reset_probability": 0.15,
                "driver_memory": "6g",
                "frac": frac,
                "edges": edges,
                "nodes": int(round(4_847_571 * frac)),
                "run": run_no,
                "startup_seconds": 4.0,
                "prepare_seconds": 2.0,
                "seconds": value,
                "edges_per_sec": int(edges / value),
                "rank_sum": 1.0,
                "max_pagerank": 0.1,
                "rank_sum_error": 0.0,
                "spark_version": "3.5.1",
                "python_version": "3.11.9",
            })
    return pd.DataFrame(rows)


def test_master_slug_and_parallelism():
    assert bench.master_slug("local[*]") == "localall"
    assert bench.master_slug("local[1]") == "local1"
    assert bench.master_slug("local[4]") == "local4"
    assert bench.master_parallelism("local[1]") == 1
    assert bench.master_parallelism("local[4]") == 4
    assert bench.master_parallelism("local[*]") == (os.cpu_count() or 0)


def test_summarize_seconds_uses_all_values():
    result = bench.summarize_seconds([10.0, 12.0, 14.0])
    assert result["median_seconds"] == 12.0
    assert result["raw_seconds"] == [10.0, 12.0, 14.0]
    assert result["std_seconds"] == 1.63
    assert result["iqr_seconds"] == 2.0


def test_validate_repeats_rejects_less_than_three():
    frame = pd.DataFrame({
        "frac": [0.1, 0.1],
        "shuffle_partitions": [128, 128],
    })
    with pytest.raises(ValueError, match="重复次数不足"):
        bench.validate_repeats(frame, ["frac", "shuffle_partitions"], 3)


def test_build_summary_computes_speedup_and_best_shuffle(monkeypatch, tmp_path):
    local1 = make_rows(
        "local[1]", [0.1], 32, {"0.1": [30.0, 32.0, 31.0]}
    )
    local4 = make_rows(
        "local[4]", [0.1], 32, {"0.1": [15.0, 16.0, 14.0]}
    )
    localall = make_rows(
        "local[*]",
        [0.05, 0.1, 0.25, 0.5, 1.0],
        128,
        {
            "0.05": [10.0, 10.5, 9.5],
            "0.1": [5.0, 6.0, 4.0],
            "0.25": [12.0, 13.0, 11.0],
            "0.5": [20.0, 21.0, 19.0],
            "1.0": [42.0, 39.0, 38.0],
        },
    )
    localall_parallel = make_rows(
        "local[*]", [0.1], 32, {"0.1": [5.0, 6.0, 4.0]}
    )
    parallel = pd.concat(
        [local1, local4, localall_parallel], ignore_index=True
    )
    parallel["experiment"] = "parallel"
    shuffle = []
    for partitions, values in {
        8: [8.0, 9.0, 7.0],
        32: [5.0, 6.0, 4.0],
        128: [5.0, 6.0, 4.0],
        400: [7.0, 8.0, 6.0],
    }.items():
        frame = make_rows(
            "local[*]", [0.1], partitions, {"0.1": values}
        )
        frame["experiment"] = "shuffle"
        shuffle.append(frame)

    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    local1.to_csv(tmp_path / "livejournal_pagerank_scale_local1.csv",
                  index=False, encoding="utf-8-sig")
    local4.to_csv(tmp_path / "livejournal_pagerank_scale_local4.csv",
                  index=False, encoding="utf-8-sig")
    localall.to_csv(tmp_path / "livejournal_pagerank_scale_localall.csv",
                    index=False, encoding="utf-8-sig")
    pd.concat(shuffle, ignore_index=True).to_csv(
        tmp_path / "livejournal_pagerank_shuffle.csv",
        index=False,
        encoding="utf-8-sig",
    )
    parallel.to_csv(
        tmp_path / "livejournal_pagerank_parallel.csv",
        index=False,
        encoding="utf-8-sig",
    )
    monkeypatch.setattr(
        bench, "save_json", lambda payload, name: payload
    )
    monkeypatch.setattr(bench, "plot_benchmark", lambda payload, tag: None)

    args = SimpleNamespace(
        dataset="livejournal",
        repeats=3,
        parallel_frac=0.1,
        parallel_partitions=32,
        shuffle_frac=0.1,
        partitions=128,
        physical_shards=True,
        bucket_count=100,
        max_iter=3,
        reset_probability=0.15,
        driver_memory="6g",
    )
    summary = bench.build_benchmark_summary(args)

    assert summary["scale"][0]["repeats"] == 3
    assert len(summary["scale"][0]["raw_seconds"]) == 3
    local4_summary = next(
        item for item in summary["parallel"] if item["master"] == "local[4]"
    )
    assert np.isclose(local4_summary["speedup_vs_local1"], 31.0 / 15.0, atol=1e-4)
    assert summary["best_shuffle_partitions"] == 32
    assert summary["scale"][0]["median_seconds"] == 10.0
    assert summary["parameters"]["repeats"] == 3
    assert np.isclose(summary["scale_growth"]["edge_ratio"], 20.0)
    assert summary["scale_growth"]["saturation_observed"] is False
    assert summary["scale_growth"]["saturation_frac"] is None
    assert summary["scale_growth"]["saturation_edges"] is None
    assert any("单机多核" in text for text in summary["conclusions"])
    assert any("尚未观察到饱和平台" in text for text in summary["conclusions"])
