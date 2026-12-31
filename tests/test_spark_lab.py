# -*- coding: utf-8 -*-
"""模块 6 Spark 优化实验室：矩阵、Event Log、聚合与页面测试。"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import dashboard_ui as ui
from src.dashboard_pages import spark_lab as page
from src.network_lab import framework
from src.network_lab import spark_experiments as lab
from src import validate_network_results as result_validator


ROOT = Path(__file__).resolve().parent.parent


def test_experiment_matrix_has_seven_groups_and_one_factor_per_comparison():
    matrix = lab.experiment_matrix()
    assert len(matrix) == 16
    assert {item.group for item in matrix} == set(lab.REQUIRED_GROUPS)
    factor_key = {
        "shuffle_partitions": "shuffle_partitions",
        "aqe": "aqe",
        "join_strategy": "join_strategy",
        "cache": "cache_enabled",
        "checkpoint": "checkpoint_enabled",
        "skew": "distribution",
        "parallelism": "master",
    }
    for group in lab.REQUIRED_GROUPS:
        items = [item for item in matrix if item.group == group]
        baselines = [item for item in items if item.is_baseline]
        assert len(baselines) == 1
        baseline = baselines[0].settings()
        for item in items:
            if item is baselines[0]:
                continue
            settings = item.settings()
            changed = {
                key for key in settings if settings[key] != baseline[key]
            }
            assert changed == {factor_key[group]}
    masters = {item.master for item in matrix if item.group == "parallelism"}
    assert masters == {"local[1]", "local[4]", "local-cluster[2,1,1024]"}


def test_signature_is_stable_and_combine_keeps_event_metrics():
    first = lab.deterministic_signature({"b": 2, "a": [1, 3]})
    second = lab.deterministic_signature({"a": [1, 3], "b": 2})
    assert first == second and len(first) == 64
    config = lab.config_by_id("shuffle_8")
    event = {
        "event_log_file": "local-1",
        "event_log_sha256": "a" * 64,
        "application_id": "local-1",
        "groups": {
            "spark_lab:shuffle_8:formal:1": {
                "job_count": 2,
                "stage_count": 3,
                "shuffle_write_bytes": 1234,
                "task_count": 4,
                "slowest_stage_name": "Exchange",
                "slowest_stage_duration_ms": 88.0,
            }
        },
    }
    record = {
        "phase": "formal",
        "repeat": 1,
        "job_group_id": "spark_lab:shuffle_8:formal:1",
        "status": "success",
        "runtime_seconds": 1.5,
        "output_signature": first,
        "output_summary": {"x": 1},
    }
    row = lab.combine_run_and_event(
        config,
        record,
        event,
        input_signature="b" * 64,
    )
    assert row["group"] == "shuffle_partitions"
    assert row["factor"] == "shuffle.partitions"
    assert row["shuffle_write_bytes"] == 1234
    assert row["slowest_stage_duration_ms"] == 88.0
    assert row["task_count"] == 4
    assert set(lab.RUN_COLUMNS).issubset(row)


def test_parse_event_log_extracts_plan_tasks_spill_gc_and_stage(tmp_path):
    path = tmp_path / "local-test"
    events = [
        {"Event": "SparkListenerLogStart", "Spark Version": "3.5.1"},
        {"Event": "SparkListenerApplicationStart", "App ID": "app-1", "Timestamp": 1000},
        {
            "Event": "org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionStart",
            "executionId": 7,
            "physicalPlanDescription": "BroadcastHashJoin\nExchange hashpartitioning\nSortMergeJoin",
        },
        {
            "Event": "SparkListenerJobStart",
            "Job ID": 1,
            "Submission Time": 1100,
            "Stage IDs": [2],
            "Properties": {
                "spark.jobGroup.id": "spark_lab:test:formal:1",
                "spark.sql.execution.id": "7",
            },
        },
        {
            "Event": "SparkListenerStageSubmitted",
            "Stage Info": {
                "Stage ID": 2,
                "Stage Attempt ID": 0,
                "Stage Name": "join stage",
                "Submission Time": 1120,
            },
        },
    ]
    metrics = {
        "Memory Bytes Spilled": 100,
        "Disk Bytes Spilled": 20,
        "JVM GC Time": 30,
        "Executor Run Time": 80,
        "Executor CPU Time": 50,
        "Shuffle Read Metrics": {
            "Remote Bytes Read": 10,
            "Local Bytes Read": 15,
            "Total Records Read": 4,
        },
        "Shuffle Write Metrics": {
            "Shuffle Bytes Written": 200,
            "Shuffle Records Written": 5,
        },
    }
    for task_id, launch, finish in ((10, 1200, 1240), (11, 1200, 1290), (12, 1300, 1330)):
        events.append(
            {
                "Event": "SparkListenerTaskEnd",
                "Stage ID": 2,
                "Stage Attempt ID": 0,
                "Task End Reason": {"Reason": "Success"},
                "Task Info": {"Task ID": task_id, "Index": task_id - 10, "Launch Time": launch, "Finish Time": finish},
                "Task Metrics": metrics,
            }
        )
    events.extend(
        [
            {
                "Event": "SparkListenerStageCompleted",
                "Stage Info": {
                    "Stage ID": 2,
                    "Stage Attempt ID": 0,
                    "Stage Name": "join stage",
                    "Submission Time": 1120,
                    "Completion Time": 1420,
                },
            },
            {"Event": "SparkListenerJobEnd", "Job ID": 1, "Completion Time": 1450, "Job Result": {"Result": "JobSucceeded"}},
            {"Event": "SparkListenerApplicationEnd", "Timestamp": 1500},
        ]
    )
    path.write_text("\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8")

    parsed = lab.parse_event_log(path)
    assert parsed["application_id"] == "app-1"
    assert parsed["app_duration_ms"] == 500
    group = parsed["groups"]["spark_lab:test:formal:1"]
    assert group["task_count"] == 3 and group["stage_count"] == 1
    assert group["shuffle_write_bytes"] == 600
    assert group["shuffle_read_bytes"] == 75
    assert group["memory_spill_bytes"] == 300
    assert group["disk_spill_bytes"] == 60
    assert group["gc_time_ms"] == 90
    assert group["task_p50_ms"] == 40
    assert group["task_max_ms"] == 90
    assert group["slowest_stage_name"] == "join stage"
    assert group["slowest_stage_duration_ms"] == 300
    assert group["exchange_count"] == 1
    assert group["broadcast_join_count"] == 1
    assert group["sort_merge_join_count"] == 1


def _fake_run_rows():
    rows = []
    signature = "f" * 64
    for config in lab.experiment_matrix():
        input_signature = (
            "e" * 64
            if config.workload == lab.SYNTHETIC_WORKLOAD
            else "d" * 64
        )
        for repeat in range(1, 4):
            rows.append(
                {
                    **config.to_dict(),
                    "phase": "formal",
                    "repeat": repeat,
                    "status": "success",
                    "runtime_seconds": float(repeat),
                    "shuffle_read_bytes": 10.0,
                    "shuffle_write_bytes": 20.0,
                    "memory_spill_bytes": 0.0,
                    "disk_spill_bytes": 0.0,
                    "gc_time_ms": 1.0,
                    "executor_run_time_ms": 2.0,
                    "task_count": 4.0,
                    "task_p50_ms": 1.0,
                    "task_p95_ms": 2.0,
                    "task_max_ms": 3.0,
                    "stage_work_ms": 5.0,
                    "job_span_ms": 6.0,
                    "slowest_stage_duration_ms": 4.0,
                    "exchange_count": 2,
                    "broadcast_join_count": 1 if config.join_strategy == "broadcast" else 0,
                    "sort_merge_join_count": 1 if config.join_strategy == "sort_merge" else 0,
                    "slowest_stage_name": "Exchange",
                    "input_signature": input_signature,
                    "output_signature": signature,
                    "event_log_file": f"local-{config.config_id}-{repeat}",
                    "event_log_sha256": "a" * 64,
                    "application_id": f"app-{config.config_id}-{repeat}",
                }
            )
    return rows


def test_aggregates_use_median_and_comparisons_cover_nine_pairs():
    rows = _fake_run_rows()
    aggregates = lab.build_aggregates(rows)
    comparisons = lab.build_comparisons(aggregates)
    assert len(aggregates) == 16
    shuffle = next(item for item in aggregates if item["config_id"] == "shuffle_8")
    assert shuffle["formal_runs"] == 3
    assert shuffle["median_runtime_seconds"] == 2.0
    assert shuffle["all_success"] is True
    assert len(comparisons) == 9
    assert all(item["result_consistent"] is True for item in comparisons)


def _write_page_fixture(base: Path):
    directory = base / "results" / "spark_lab"
    directory.mkdir(parents=True)
    scope = framework.ModuleScope(
        dataset="facebook",
        tag="facebook",
        graph_scope="full",
        graph_type="undirected",
    )
    groups = [
        {
            "group": "shuffle_partitions",
            "factor": "shuffle.partitions",
            "description": "测试分区数",
            "baseline_config": "shuffle_8",
            "configs": ["shuffle_8", "shuffle_64"],
            "levels": ["8", "64"],
        }
    ]
    payload = framework.build_result_envelope(
        module="spark_lab",
        scope=scope,
        parameters={"repeats": 3, "warmup_runs": 1, "run_kind": "official"},
        input_info={"vertices": 4039, "edges": 88234},
        result={
            "environment": {
                "spark_version": "3.5.1",
                "java_version": "17",
                "python_version": "3.11",
                "logical_cpu_count": 8,
            },
            "experiment_groups": groups,
            "checks": {"test": True},
            "limitations": ["耗时只代表测试环境"],
            "files": {
                "summary": "results/spark_lab/facebook_summary.json",
                "runs": "results/spark_lab/facebook_runs.csv",
                "aggregates": "results/spark_lab/facebook_aggregates.csv",
                "comparisons": "results/spark_lab/facebook_comparisons.csv",
            },
        },
        limitations=["测试限制"],
        script="tests/test_spark_lab.py",
        generated_at_utc="2026-12-31T00:00:00+00:00",
    )
    (directory / page.SUMMARY_FILE).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    runs = []
    for row in _fake_run_rows():
        if row["config_id"] in {"shuffle_8", "shuffle_64"}:
            runs.append(row)
    pd.DataFrame(runs).to_csv(directory / page.RUNS_FILE, index=False, encoding="utf-8-sig")
    aggregates = [
        item
        for item in lab.build_aggregates(_fake_run_rows())
        if item["config_id"] in {"shuffle_8", "shuffle_64"}
    ]
    pd.DataFrame(aggregates).to_csv(
        directory / page.AGGREGATES_FILE, index=False, encoding="utf-8-sig"
    )
    comparisons = [
        item
        for item in lab.build_comparisons(lab.build_aggregates(_fake_run_rows()))
        if item["group"] == "shuffle_partitions"
    ]
    pd.DataFrame(comparisons).to_csv(
        directory / page.COMPARISONS_FILE, index=False, encoding="utf-8-sig"
    )
    return directory


def test_page_reads_real_result_files_and_missing_state_fails_closed(tmp_path, monkeypatch):
    directory = _write_page_fixture(tmp_path)
    monkeypatch.setattr(page, "SPARK_LAB_DIR", directory)
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.spark_lab import render\n"
        "render('facebook')\n"
    ) % str(ROOT)
    ui.set_formal_mode(True)
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    labels = {metric.label for metric in app.metric}
    assert {"因素组", "受控配置", "正式运行", "基线中位耗时", "对比中位耗时"} <= labels
    assert "Spark 优化实验室" in {item.value for item in app.subheader}
    assert len(app.dataframe) >= 3

    monkeypatch.setattr(page, "SPARK_LAB_DIR", tmp_path / "missing")
    ui.set_formal_mode(False)
    missing = AppTest.from_string(script, default_timeout=30).run()
    assert not missing.exception
    assert any("暂无结果" in item.value for item in missing.info)


def test_committed_spark_lab_results_pass_validation_and_real_page():
    summary = framework.load_module_summary(module="spark_lab", tag="facebook", root=ROOT / "results")
    assert summary is not None
    assert summary["status"] == "success"
    assert all(summary["result"]["checks"].values())
    errors = result_validator.validate_spark_lab_result(summary, ROOT / "results")
    assert errors == []

    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.spark_lab import render\n"
        "render('facebook')\n"
    ) % str(ROOT)
    ui.set_formal_mode(True)
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert "Spark 优化实验室" in {item.value for item in app.subheader}
    assert len(app.get("plotly_chart")) == 1
    assert len(app.dataframe) >= 3


def test_spark_validator_rejects_inconsistent_output_signature(tmp_path):
    target = tmp_path / "results" / "spark_lab"
    shutil.copytree(ROOT / "results" / "spark_lab", target)
    runs_path = target / "facebook_runs.csv"
    frame = pd.read_csv(runs_path, encoding="utf-8-sig")
    mask = (
        (frame["phase"] == "formal")
        & (frame["config_id"] == "shuffle_8")
    )
    frame.loc[mask, "output_signature"] = "0" * 64
    frame.to_csv(runs_path, index=False, encoding="utf-8-sig")
    summary = json.loads(
        (target / "facebook_summary.json").read_text(encoding="utf-8")
    )
    errors = result_validator.validate_spark_lab_result(summary, tmp_path / "results")
    assert any("图基准输出校验值不一致" in error for error in errors)
