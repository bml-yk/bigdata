# -*- coding: utf-8 -*-
"""Validate versioned result envelopes for network experiment modules."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network_lab.framework import (  # noqa: E402
    MODULE_IDS,
    RESULTS_ROOT,
    validate_result_envelope,
)


BOWTIE_REGIONS = {
    "in",
    "core",
    "out",
    "tubes",
    "tendrils",
    "disconnected",
}


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_bowtie_result(payload: dict, results_root: Path) -> list[str]:
    errors: list[str] = []
    result = payload.get("result") or {}
    regions = result.get("regions")
    flows = result.get("flows")
    checks = result.get("checks") or {}
    input_info = payload.get("input") or {}
    main_scc = result.get("main_scc") or {}

    if not isinstance(regions, list) or len(regions) != 6:
        errors.append("bowtie: regions 必须是 6 个区域")
        return errors
    region_ids = [item.get("region") for item in regions]
    if set(region_ids) != BOWTIE_REGIONS or len(region_ids) != len(set(region_ids)):
        errors.append("bowtie: 区域标识缺失、重复或不属于六类标准区域")

    try:
        region_sum = sum(int(item.get("node_count")) for item in regions)
        vertices = int(input_info.get("vertices"))
    except (TypeError, ValueError):
        errors.append("bowtie: 节点数或输入顶点数不是整数")
    else:
        if region_sum != vertices:
            errors.append(f"bowtie: 六区域节点数之和 {region_sum} != 输入 {vertices}")
        if checks.get("partition_node_sum") != region_sum:
            errors.append("bowtie: checks.partition_node_sum 与区域表不一致")
        if checks.get("matches_input_nodes") is not True:
            errors.append("bowtie: matches_input_nodes 不是 true")

    core = next((item for item in regions if item.get("region") == "core"), {})
    if core.get("node_count") != main_scc.get("node_count"):
        errors.append("bowtie: 主 SCC 节点数与 core 区域不一致")

    if not isinstance(flows, list) or len(flows) != 36:
        errors.append("bowtie: flows 必须包含 6 × 6 个有向组合")
    else:
        pairs = {
            (item.get("source_region"), item.get("target_region"))
            for item in flows
        }
        expected_pairs = {
            (source, target)
            for source in BOWTIE_REGIONS
            for target in BOWTIE_REGIONS
        }
        if pairs != expected_pairs or len(flows) != len(pairs):
            errors.append("bowtie: flows 组合缺失或重复")
        try:
            flow_sum = sum(int(item.get("edge_count")) for item in flows)
            directed_edges = int(result.get("directed_edges"))
        except (TypeError, ValueError):
            errors.append("bowtie: 流向边数不是整数")
        else:
            if flow_sum != directed_edges:
                errors.append(
                    f"bowtie: 流向矩阵合计 {flow_sum} != 有向边 {directed_edges}"
                )

    reciprocity = result.get("global_reciprocity_rate")
    if not _finite_number(reciprocity) or not 0 <= float(reciprocity) <= 1:
        errors.append("bowtie: global_reciprocity_rate 必须在 [0, 1]")

    for name in ("regions", "flows", "top_sccs"):
        relative = (result.get("files") or {}).get(name)
        if not isinstance(relative, str) or not relative:
            errors.append(f"bowtie: files.{name} 缺失")
            continue
        if relative.startswith("/") or ".." in Path(relative).parts:
            errors.append(f"bowtie: files.{name} 不是安全的相对路径")
            continue
        if not (Path(results_root).parent / relative).is_file():
            errors.append(f"bowtie: 结果文件不存在：{relative}")
    return errors


PROPAGATION_STRATEGIES = {
    "degree",
    "pagerank",
    "kcore",
    "cross_community",
    "random",
}
PROPAGATION_FILES = (
    "strategies",
    "curves",
    "runs",
    "run_curves",
    "targets",
    "overlap",
    "wins",
    "seeds",
)
PROPAGATION_REQUIRED_CHECKS = (
    "five_strategies_present",
    "seed_count_equal_across_strategies",
    "repeats_match_for_all_strategies",
    "all_runs_saved",
    "random_seed_sets_at_least_three",
    "curves_monotonic",
    "coverage_in_range",
    "overlap_diagonal_one",
    "overlap_in_range",
    "wins_sum_to_repeats",
    "direction_matches_dataset",
    "node_metrics_aligned",
)


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_result_path(value, results_root: Path) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    return Path(results_root).parent / relative


def validate_propagation_result(payload: dict, results_root: Path) -> list[str]:
    errors: list[str] = []
    params = payload.get("parameters") or {}
    result = payload.get("result") or {}
    checks = result.get("checks") or {}
    strategies = result.get("strategies")
    files = result.get("files") or {}

    try:
        probability = float(params.get("probability"))
        seed_count = int(params.get("seed_count"))
        repeats = int(params.get("repeats"))
        max_rounds = int(params.get("max_rounds"))
        base_seed = int(params.get("base_seed"))
    except (TypeError, ValueError):
        errors.append("propagation: parameters 缺少合法的 probability/seed_count/repeats/max_rounds/base_seed")
        return errors

    if not _finite_number(probability) or not 0.0 <= probability <= 1.0:
        errors.append("propagation: probability 必须在 [0, 1]")
    if seed_count < 1:
        errors.append("propagation: seed_count 必须大于 0")
    if repeats < 3:
        errors.append("propagation: repeats 至少为 3（随机策略至少三组种子）")
    if max_rounds < 1:
        errors.append("propagation: max_rounds 必须大于 0")
    if base_seed < 0:
        errors.append("propagation: base_seed 不能为负数")
    if params.get("run_kind") != "official" or params.get("official_result") is not True:
        errors.append("propagation: 正式结果必须标记 run_kind=official、official_result=true")
    if params.get("persistence") != "results/propagation/":
        errors.append("propagation: 正式结果 persistence 必须为 results/propagation/")
    expected_view = "undirected_projection" if payload.get("dataset") == "facebook" else "directed"
    if params.get("graph_view") != expected_view:
        errors.append("propagation: graph_view 必须为 %s" % expected_view)
    input_info = payload.get("input") or {}
    if not input_info.get("input_paths"):
        errors.append("propagation: input.input_paths 缺失")
    if input_info.get("graph_view") != expected_view:
        errors.append("propagation: input.graph_view 与图口径不一致")
    metric_sources = input_info.get("node_metric_sources") or {}
    for source_name in (
        "degree",
        "pagerank",
        "core_number",
        "community_assignments",
        "cross_community",
    ):
        if not isinstance(metric_sources.get(source_name), str) or not metric_sources.get(source_name):
            errors.append("propagation: node_metric_sources.%s 缺失" % source_name)

    if result.get("run_kind") != "official" or result.get("official_result") is not True:
        errors.append("propagation: result 必须标记 run_kind=official、official_result=true")
    if not isinstance(strategies, list) or len(strategies) != 5:
        errors.append("propagation: result.strategies 必须是 5 个策略")
    else:
        names = [item.get("strategy") for item in strategies]
        if set(names) != PROPAGATION_STRATEGIES or len(names) != len(set(names)):
            errors.append("propagation: 策略集合缺失、重复或名称非法")
        for item in strategies:
            mean = item.get("final_coverage_mean")
            if not _finite_number(mean) or not 0.0 <= float(mean) <= 1.0:
                errors.append("propagation: %s final_coverage_mean 非法" % item.get("strategy"))
            targets = item.get("target_rounds")
            if not isinstance(targets, dict):
                errors.append("propagation: %s 缺少 target_rounds" % item.get("strategy"))
                continue
            for target in ("10", "20", "30"):
                entry = targets.get(target)
                if not isinstance(entry, dict):
                    errors.append("propagation: %s 缺少目标 %s 的结果" % (item.get("strategy"), target))
                    continue
                reached = entry.get("reached_runs")
                rate = entry.get("reached_rate")
                if not isinstance(reached, int) or reached < 0 or reached > repeats:
                    errors.append("propagation: %s 目标 %s reached_runs 非法" % (item.get("strategy"), target))
                if not _finite_number(rate) or not 0.0 <= float(rate) <= 1.0:
                    errors.append("propagation: %s 目标 %s reached_rate 非法" % (item.get("strategy"), target))

    for name in PROPAGATION_REQUIRED_CHECKS:
        if checks.get(name) is not True:
            errors.append("propagation: checks.%s 必须为 true" % name)

    resolved: dict[str, Path] = {}
    for name in PROPAGATION_FILES:
        value = files.get(name)
        path = _safe_result_path(value, results_root)
        if path is None:
            errors.append("propagation: files.%s 缺失或不是安全相对路径" % name)
            continue
        if not path.is_file():
            errors.append("propagation: 结果文件不存在：%s" % value)
            continue
        resolved[name] = path

    runs_path = resolved.get("runs")
    if runs_path is not None:
        rows = _read_csv(runs_path)
        required = {
            "dataset", "tag", "strategy", "replicate", "seed_count",
            "probability", "final_covered", "final_coverage",
            "unit_new_coverage",
        }
        if not rows or not required.issubset(rows[0]):
            errors.append("propagation: runs CSV 缺少必要字段或为空")
        else:
            if len(rows) != 5 * repeats:
                errors.append("propagation: runs 行数 %d != 5 × repeats %d" % (len(rows), 5 * repeats))
            counts = Counter(row.get("strategy") for row in rows)
            for strategy in PROPAGATION_STRATEGIES:
                if counts.get(strategy, 0) != repeats:
                    errors.append("propagation: %s 的 runs 次数不等于 repeats" % strategy)
            try:
                for row in rows:
                    if int(row["seed_count"]) != seed_count:
                        errors.append("propagation: runs 存在不一致的 seed_count")
                        break
                    if abs(float(row["probability"]) - probability) > 1e-12:
                        errors.append("propagation: runs 存在不一致的 probability")
                        break
                    coverage = float(row["final_coverage"])
                    if not 0.0 <= coverage <= 1.0:
                        errors.append("propagation: runs 存在越界覆盖率")
                        break
            except (TypeError, ValueError):
                errors.append("propagation: runs 含无法解析的数值")

    curves_path = resolved.get("run_curves")
    if curves_path is not None:
        rows = _read_csv(curves_path)
        grouped: dict[tuple[str, str], list[dict]] = {}
        for row in rows:
            grouped.setdefault((row.get("strategy"), row.get("replicate")), []).append(row)
        expected_groups = 5 * repeats
        if len(grouped) != expected_groups:
            errors.append("propagation: run_curves 分组数 %d != %d" % (len(grouped), expected_groups))
        for key, group in grouped.items():
            ordered = sorted(group, key=lambda item: int(item["round"]))
            previous = -1
            if int(ordered[0]["round"]) != 0 or int(ordered[0]["cumulative_nodes"]) != seed_count:
                errors.append("propagation: 曲线 %s 起始轮次或种子覆盖错误" % (key,))
                break
            try:
                for row in ordered:
                    current = int(row["cumulative_nodes"])
                    if current < previous:
                        errors.append("propagation: 曲线 %s 累计覆盖倒退" % (key,))
                        raise StopIteration
                    previous = current
            except (TypeError, ValueError):
                errors.append("propagation: 曲线 %s 含非法累计覆盖" % (key,))
                break
            except StopIteration:
                break

    seeds_path = resolved.get("seeds")
    if seeds_path is not None:
        rows = _read_csv(seeds_path)
        fixed_counts = Counter(
            row.get("strategy") for row in rows if row.get("seed_set") == "fixed"
        )
        for strategy in PROPAGATION_STRATEGIES - {"random"}:
            if fixed_counts.get(strategy) != seed_count:
                errors.append("propagation: %s 固定种子数不等于 seed_count" % strategy)
        random_sets = {
            row.get("seed_set") for row in rows if row.get("strategy") == "random"
        }
        if len(random_sets) != repeats:
            errors.append("propagation: 随机种子组数 %d != repeats %d" % (len(random_sets), repeats))

    overlap_path = resolved.get("overlap")
    if overlap_path is not None:
        rows = _read_csv(overlap_path)
        if len(rows) != 25:
            errors.append("propagation: overlap 必须包含 5 × 5 个策略组合")
        for row in rows:
            if row.get("strategy_a") == row.get("strategy_b"):
                try:
                    value = float(row.get("mean_jaccard"))
                except (TypeError, ValueError):
                    errors.append("propagation: overlap 对角线无法解析")
                    break
                if not _finite_number(value) or abs(value - 1.0) > 1e-9:
                    errors.append("propagation: overlap 对角线必须为 1")
                    break

    wins_path = resolved.get("wins")
    if wins_path is not None:
        rows = _read_csv(wins_path)
        try:
            total_wins = sum(float(row["wins"]) for row in rows)
        except (KeyError, TypeError, ValueError):
            errors.append("propagation: wins CSV 含非法胜出次数")
        else:
            if abs(total_wins - repeats) > 1e-9:
                errors.append("propagation: wins 合计 %.4f != repeats %d" % (total_wins, repeats))
    return errors


SPARK_LAB_GROUPS = {
    "shuffle_partitions",
    "aqe",
    "join_strategy",
    "cache",
    "checkpoint",
    "skew",
    "parallelism",
}
SPARK_LAB_CHECKS = (
    "seven_factor_groups_present",
    "warmup_runs_recorded",
    "each_config_has_three_formal_runs",
    "all_required_runs_successful",
    "graph_input_signature_consistent",
    "graph_output_signature_consistent",
    "skew_output_signature_consistent",
    "event_log_metrics_complete",
    "comparisons_cover_every_nonbaseline_config",
    "exclusive_resources_declared",
)
SPARK_LAB_RUN_COLUMNS = {
    "module",
    "group",
    "factor",
    "config_id",
    "config_label",
    "is_baseline",
    "workload",
    "phase",
    "repeat",
    "status",
    "timeout",
    "runtime_seconds",
    "master",
    "shuffle_partitions",
    "aqe_enabled",
    "join_strategy",
    "cache_enabled",
    "checkpoint_enabled",
    "data_distribution",
    "input_signature",
    "output_signature",
    "event_log_file",
    "event_log_sha256",
    "shuffle_read_bytes",
    "shuffle_write_bytes",
    "memory_spill_bytes",
    "disk_spill_bytes",
    "gc_time_ms",
    "task_p50_ms",
    "task_p95_ms",
    "task_max_ms",
    "stage_work_ms",
    "slowest_stage_name",
    "slowest_stage_duration_ms",
    "broadcast_join_count",
    "sort_merge_join_count",
}


def validate_spark_lab_result(payload: dict, results_root: Path) -> list[str]:
    errors: list[str] = []
    params = payload.get("parameters") or {}
    result = payload.get("result") or {}
    checks = result.get("checks") or {}
    files = result.get("files") or {}
    try:
        repeats = int(params.get("repeats"))
        warmup = int(params.get("warmup_runs"))
    except (TypeError, ValueError):
        errors.append("spark_lab: parameters 缺少合法 repeats/warmup_runs")
        return errors
    if repeats < 3:
        errors.append("spark_lab: repeats 至少为 3")
    if warmup < 1:
        errors.append("spark_lab: warmup_runs 至少为 1")
    if params.get("run_kind") != "official" or params.get("exclusive_resources") is not True:
        errors.append("spark_lab: 必须标记 official 且独占资源运行")
    for name in SPARK_LAB_CHECKS:
        if checks.get(name) is not True:
            errors.append(f"spark_lab: checks.{name} 必须为 true")
    groups = result.get("experiment_groups") or []
    if {item.get("group") for item in groups} != SPARK_LAB_GROUPS or len(groups) != 7:
        errors.append("spark_lab: experiment_groups 必须覆盖七个因素组")
    comparisons_summary = result.get("comparisons") or []
    resolved: dict[str, Path] = {}
    for name in ("runs", "aggregates", "comparisons"):
        path = _safe_result_path(files.get(name), results_root)
        if path is None or not path.is_file():
            errors.append(f"spark_lab: files.{name} 缺失或不存在")
        else:
            resolved[name] = path
    runs_path = resolved.get("runs")
    if runs_path is None:
        return errors
    rows = _read_csv(runs_path)
    if not rows or not SPARK_LAB_RUN_COLUMNS.issubset(rows[0]):
        errors.append("spark_lab: runs CSV 为空或缺少必要列")
        return errors
    formal = [row for row in rows if row.get("phase") == "formal"]
    warm = [row for row in rows if row.get("phase") == "warmup"]
    by_config: dict[str, list[dict]] = {}
    for row in formal:
        by_config.setdefault(row.get("config_id", ""), []).append(row)
    if len(by_config) != 16:
        errors.append(f"spark_lab: 配置数 {len(by_config)} != 16")
    for config_id, config_rows in by_config.items():
        if len(config_rows) != repeats:
            errors.append(f"spark_lab: {config_id} 正式运行数 {len(config_rows)} != {repeats}")
        if sum(row.get("status") == "success" for row in config_rows) != repeats:
            errors.append(f"spark_lab: {config_id} 存在失败、超时或非成功运行")
        if sum(row.get("config_id") == config_id for row in warm) != warmup:
            errors.append(f"spark_lab: {config_id} 预热次数不足 {warmup}")
        for row in config_rows:
            try:
                runtime = float(row.get("runtime_seconds"))
                task_count = int(row.get("task_count"))
                stage_work = float(row.get("stage_work_ms"))
            except (TypeError, ValueError):
                errors.append(f"spark_lab: {config_id} 含无法解析的耗时或任务证据")
                break
            if not _finite_number(runtime) or runtime <= 0:
                errors.append(f"spark_lab: {config_id} runtime_seconds 非正")
                break
            if task_count <= 0 or stage_work <= 0:
                errors.append(f"spark_lab: {config_id} 缺少真实 Event Log 任务证据")
                break
            digest = row.get("event_log_sha256") or ""
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                errors.append(f"spark_lab: {config_id} event_log_sha256 非法")
                break
    graph_rows = [row for row in formal if row.get("status") == "success" and row.get("workload") == "facebook_relation_degree_join"]
    skew_rows = [row for row in formal if row.get("status") == "success" and row.get("workload") == "same_total_key_skew_aggregation"]
    if len({row.get("input_signature") for row in graph_rows}) != 1:
        errors.append("spark_lab: 图基准输入校验值不一致")
    if len({row.get("output_signature") for row in graph_rows}) != 1:
        errors.append("spark_lab: 图基准输出校验值不一致")
    if len({row.get("output_signature") for row in skew_rows}) != 1:
        errors.append("spark_lab: 倾斜对照最终输出校验值不一致")
    if len({row.get("input_signature") for row in skew_rows}) != 2:
        errors.append("spark_lab: 倾斜与平衡输入应能区分")
    join_rows = [row for row in graph_rows if row.get("group") == "join_strategy"]
    broadcast_rows = [row for row in join_rows if row.get("join_strategy") == "broadcast"]
    sort_merge_rows = [row for row in join_rows if row.get("join_strategy") == "sort_merge"]
    if not broadcast_rows or not any(int(float(row["broadcast_join_count"])) > 0 for row in broadcast_rows):
        errors.append("spark_lab: Broadcast 配置的物理计划未发现 Broadcast Join")
    if not sort_merge_rows or not any(int(float(row["sort_merge_join_count"])) > 0 for row in sort_merge_rows):
        errors.append("spark_lab: Sort Merge 配置的物理计划未发现 SortMergeJoin")
    parallel_masters = {
        row.get("master") for row in graph_rows if row.get("group") == "parallelism"
    }
    if not {"local[1]", "local[4]"}.issubset(parallel_masters) or not any(
        str(master).startswith("local-cluster[") for master in parallel_masters
    ):
        errors.append("spark_lab: 并行度组必须包含 local[1]、local[4] 与 local-cluster")
    if not comparisons_summary or len(comparisons_summary) != 9:
        errors.append("spark_lab: 应有 9 组相对基线的配置比较")
    comparisons_path = resolved.get("comparisons")
    if comparisons_path is not None:
        compare_rows = _read_csv(comparisons_path)
        if len(compare_rows) != 9:
            errors.append("spark_lab: comparisons CSV 行数不是 9")
        if any(row.get("result_consistent") not in {"True", "true", "1"} for row in compare_rows):
            errors.append("spark_lab: 存在业务输出校验不一致的配置比较")
    aggregates_path = resolved.get("aggregates")
    if aggregates_path is not None:
        aggregate_rows = _read_csv(aggregates_path)
        if len(aggregate_rows) != 16:
            errors.append("spark_lab: aggregates CSV 行数不是 16")
        if any(row.get("all_success") not in {"True", "true", "1"} for row in aggregate_rows):
            errors.append("spark_lab: aggregates 中存在非全成功配置")
    return errors


def validate_aggregation_result(payload: dict, results_root: Path) -> list[str]:
    errors: list[str] = []
    result = payload.get("result") or {}
    metrics = result.get("metrics") or {}
    checks = result.get("checks") or {}
    files = result.get("files") or {}
    tag = payload.get("tag")
    dataset = payload.get("dataset")
    scope = payload.get("scope") or {}

    required_metrics = {
        "triangles",
        "clustering",
        "degree_assortativity",
        "reciprocity",
        "community_connections",
        "shortest_paths",
    }
    missing_metrics = sorted(required_metrics - set(metrics))
    if missing_metrics:
        errors.append("aggregation: 缺少指标 %s" % missing_metrics)
        return errors

    for name, metric in metrics.items():
        if not isinstance(metric, dict):
            errors.append("aggregation: metrics.%s 必须是对象" % name)
            continue
        for field in ("scope", "formula", "explanation", "social_meaning", "method"):
            if not isinstance(metric.get(field), str) or not metric[field].strip():
                errors.append("aggregation: metrics.%s.%s 不能为空" % (name, field))

    if dataset == "facebook":
        if scope.get("graph_scope") != "full":
            errors.append("aggregation: Facebook 必须是 full 全量口径")
        if metrics["triangles"].get("value", {}).get("measurement_mode") != "exact_full":
            errors.append("aggregation: Facebook 三角形必须是 exact_full")
        if metrics["reciprocity"].get("status") != "not_applicable":
            errors.append("aggregation: Facebook 互惠率必须标为 not_applicable")
    elif dataset == "livejournal" and tag == "livejournal_e1":
        if scope.get("graph_scope") != "sample" or scope.get("sample_frac") != 0.01:
            errors.append("aggregation: LiveJournal 必须是 1% 样本口径")
        expected_mode = "exact_within_1pct_edge_sample_not_full_estimate"
        if (
            metrics["triangles"].get("value", {}).get("measurement_mode")
            != expected_mode
        ):
            errors.append("aggregation: LiveJournal 三角形必须标明样本内精确值")
    else:
        errors.append("aggregation: 仅支持 facebook / livejournal_e1")

    clustering = metrics["clustering"].get("value") or {}
    average_clustering = clustering.get("average_local_clustering")
    if not _finite_number(average_clustering) or not 0 <= average_clustering <= 1:
        errors.append("aggregation: average_local_clustering 必须在 0 到 1 之间")
    transitivity = clustering.get("global_transitivity")
    if not _finite_number(transitivity) or not 0 <= transitivity <= 1:
        errors.append("aggregation: global_transitivity 必须在 0 到 1 之间")

    community = metrics["community_connections"].get("value") or {}
    try:
        if (
            int(community["undirected_internal_edges"])
            + int(community["undirected_cross_community_edges"])
            != int(community["undirected_total_edges"])
        ):
            errors.append("aggregation: 无向社区内外边数之和不等于总边数")
        if dataset == "livejournal":
            if (
                int(community["directed_internal_edges"])
                + int(community["directed_cross_community_edges"])
                != int(community["directed_total_edges"])
            ):
                errors.append("aggregation: 有向社区内外边数之和不等于总边数")
    except (KeyError, TypeError, ValueError):
        errors.append("aggregation: 社区边数拆分字段缺失或非法")

    reciprocity_metric = metrics["reciprocity"]
    if dataset == "livejournal":
        reciprocity = reciprocity_metric.get("value") or {}
        try:
            directed = int(reciprocity["directed_edges"])
            reciprocal_ordered = int(reciprocity["reciprocal_ordered_edges"])
            reciprocal_pairs = int(reciprocity["reciprocal_pairs"])
            if reciprocal_ordered != 2 * reciprocal_pairs:
                errors.append("aggregation: 互惠有序边数必须等于 2 × 互惠对数")
            if directed <= 0:
                errors.append("aggregation: 互惠率分母必须大于 0")
            elif not math.isclose(
                float(reciprocity["rate"]),
                reciprocal_ordered / directed,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                errors.append("aggregation: 互惠率与分子分母不一致")
        except (KeyError, TypeError, ValueError):
            errors.append("aggregation: 互惠率分子分母缺失或非法")

    paths = metrics["shortest_paths"].get("value") or {}
    landmarks = paths.get("landmarks")
    reach = paths.get("mean_reachable_fraction")
    if not isinstance(landmarks, int) or landmarks <= 0:
        errors.append("aggregation: 最短路径地标数必须为正整数")
    if not _finite_number(reach) or not 0 <= reach <= 1:
        errors.append("aggregation: 平均可达比例必须在 0 到 1 之间")
    finite_pairs = paths.get("finite_pairs")
    if not isinstance(finite_pairs, int) or finite_pairs < 0:
        errors.append("aggregation: finite_pairs 必须是非负整数")
    elif finite_pairs > 0 and not _finite_number(paths.get("mean_finite_distance")):
        errors.append("aggregation: 存在可达节点时必须有有限路径平均长度")

    if checks.get("all_passed") is not True:
        errors.append("aggregation: checks.all_passed 不是 true")

    for key in (
        "community_density_top",
        "cross_community_edges_top",
        "path_samples",
        "clustering_by_degree",
    ):
        relative = files.get(key)
        path = _safe_result_path(relative, results_root)
        if path is None or not path.is_file():
            errors.append("aggregation: %s 文件不存在或路径不安全" % key)
            continue
        try:
            rows = _read_csv(path)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            errors.append("aggregation: %s 无法读取：%s" % (key, exc))
            continue
        if not rows:
            errors.append("aggregation: %s 为空" % key)
            continue
        if not {"dataset", "tag", "scope"} <= set(rows[0]):
            errors.append("aggregation: %s 缺少 dataset/tag/scope" % key)
    return errors


MODULE_VALIDATORS = {
    "bowtie": validate_bowtie_result,
    "aggregation": validate_aggregation_result,
    "propagation": validate_propagation_result,
    "spark_lab": validate_spark_lab_result,
}


def validate_results(root: Path = RESULTS_ROOT) -> tuple[list[str], list[dict]]:
    root = Path(root)
    errors: list[str] = []
    payloads: list[dict] = []
    for module in MODULE_IDS:
        module_dir = root / module
        if not module_dir.is_dir():
            continue
        for path in sorted(module_dir.glob("*_summary.json")):
            label = path.relative_to(root).as_posix()
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{label}: 无法读取：{exc}")
                continue
            try:
                validate_result_envelope(payload)
            except ValueError as exc:
                errors.append(f"{label}: {exc}")
                continue
            expected_tag = path.name[: -len("_summary.json")]
            if payload.get("module") != module:
                errors.append(f"{label}: module={payload.get('module')} 与目录不一致")
            if payload.get("tag") != expected_tag:
                errors.append(f"{label}: tag={payload.get('tag')} 与文件名不一致")
            validator = MODULE_VALIDATORS.get(module)
            if validator:
                errors.extend(f"{label}: {item}" for item in validator(payload, root))
            payloads.append(payload)
    if not payloads:
        errors.append(f"{root}: 没有找到任何网络实验汇总结果")
    return errors, payloads


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验网络实验模块统一结果")
    parser.add_argument("--root", type=Path, default=RESULTS_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors, payloads = validate_results(args.root)
    if errors:
        for error in errors:
            print("FAIL", error)
        raise SystemExit(1)
    for payload in payloads:
        print(f"PASS {payload['module']} {payload['tag']} schema={payload['schema_version']}")
    print(f"网络实验结果校验通过：{len(payloads)} 项")


if __name__ == "__main__":
    main()
