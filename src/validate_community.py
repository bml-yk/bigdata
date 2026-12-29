# -*- coding: utf-8 -*-
"""
validate_community.py —— 乙 Issue #4 社区结果强校验。

必交文件缺失、字段为空、CSV/JSON 数字不一致、把确定性 LPA 误标成随机实验，
都会直接 FAIL，而不是跳过检查。
"""
import csv
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"

FACEBOOK_SUMMARY = "facebook_community_summary.json"
FACEBOOK_EGO_CSV = "facebook_circles_nmi.csv"
FACEBOOK_STABILITY_CSV = "facebook_louvain_stability.csv"
FACEBOOK_PAIRWISE_CSV = "facebook_stability_pairwise_nmi.csv"
LPA_SUMMARY = "livejournal_e1_lpa_summary.json"
LPA_DIAGNOSTICS = "livejournal_e1_lpa_diagnostics.json"
LPA_STABILITY_CSV = "livejournal_e1_lpa_stability.csv"
LPA_PAIRWISE_CSV = "livejournal_e1_lpa_pairwise_nmi.csv"
LPA_COMPONENTS_JSON = "livejournal_e1_components_summary.json"

LPA_REQUIRED_RUNS = 5
LPA_EXPECTED_PAIRS = LPA_REQUIRED_RUNS * (LPA_REQUIRED_RUNS - 1) // 2
LPA_GRAPH_TYPE = "undirected_projection"
LPA_EDGE_PROCESSING = "canonical_unordered_pairs_self_loops_removed_deduplicated"
LPA_EXPECTED_RUNS = set(range(1, LPA_REQUIRED_RUNS + 1))
LPA_EXPECTED_PAIR_KEYS = {
    (a, b)
    for a in range(1, LPA_REQUIRED_RUNS + 1)
    for b in range(a + 1, LPA_REQUIRED_RUNS + 1)
}

EPS = 1e-4


def load_json(root, relative_path):
    path = Path(root) / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_csv(root, relative_path):
    path = Path(root) / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_json_or_error(root, relative_path, errors):
    try:
        return load_json(root, relative_path)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        errors.append("无法读取 %s：%s" % (relative_path, exc))
        return None


def read_csv_or_error(root, relative_path, errors):
    try:
        return read_csv(root, relative_path)
    except (FileNotFoundError, OSError, UnicodeDecodeError) as exc:
        errors.append("无法读取 %s：%s" % (relative_path, exc))
        return None


def as_float(row, key):
    value = row.get(key)
    if value in (None, ""):
        raise ValueError("缺少数值列 %s" % key)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s 不是有限数值" % key)
    return number


def as_int(row, key):
    return int(as_float(row, key))


def close(a, b, tolerance=EPS):
    return abs(float(a) - float(b)) <= tolerance


def mean(values):
    return sum(values) / len(values) if values else None


def validate_facebook(root, errors, details):
    summary = load_json(root, "results/" + FACEBOOK_SUMMARY)
    ego_rows = read_csv(root, "results/" + FACEBOOK_EGO_CSV)
    stability_rows = read_csv(root, "results/" + FACEBOOK_STABILITY_CSV)
    pairwise_rows = read_csv(root, "results/" + FACEBOOK_PAIRWISE_CSV)

    required_top = [
        "dataset", "scope", "nodes", "edges", "labelled_nodes",
        "labelled_node_ratio", "circles", "ego_aggregate", "louvain",
        "largest_community_ratio",
    ]
    missing = [key for key in required_top if key not in summary]
    if missing:
        errors.append("%s 缺字段 %s" % (FACEBOOK_SUMMARY, missing))

    if summary.get("dataset") != "facebook" or summary.get("scope") != "full":
        errors.append("Facebook 社区汇总必须标记 dataset=facebook、scope=full")

    nodes = int(summary["nodes"])
    edges = int(summary["edges"])
    if nodes != 4039 or edges != 88234:
        errors.append("Facebook 总体图规模应为 4039 节点 / 88234 边")

    labelled_nodes = int(summary["labelled_nodes"])
    labelled_ratio = float(summary["labelled_node_ratio"])
    if not close(labelled_ratio, labelled_nodes / nodes):
        errors.append("Facebook 全局 labelled_node_ratio 与 labelled_nodes/nodes 不一致")

    required_ego_columns = {
        "ego", "nodes", "edges", "circles", "labelled_nodes",
        "labelled_node_ratio", "modularity", "nmi", "largest_community",
        "largest_community_ratio", "average_community_size",
        "singleton_community_ratio",
    }
    if not ego_rows:
        errors.append("%s 为空" % FACEBOOK_EGO_CSV)
    else:
        columns = set(ego_rows[0].keys())
        missing_columns = required_ego_columns - columns
        if missing_columns:
            errors.append("%s 缺列 %s" % (FACEBOOK_EGO_CSV, sorted(missing_columns)))

    ego_largest = []
    ego_labelled_ratio = []
    for index, row in enumerate(ego_rows, start=1):
        try:
            row_nodes = as_int(row, "nodes")
            labelled = as_int(row, "labelled_nodes")
            largest = as_int(row, "largest_community")
            ratio = as_float(row, "largest_community_ratio")
            avg_size = as_float(row, "average_community_size")
            singleton_ratio = as_float(row, "singleton_community_ratio")
            labelled_ratio_row = as_float(row, "labelled_node_ratio")
            nmi = as_float(row, "nmi")
            modularity = as_float(row, "modularity")
        except (ValueError, KeyError) as exc:
            errors.append("%s 第 %d 行数值异常：%s" % (FACEBOOK_EGO_CSV, index, exc))
            continue

        if not close(labelled_ratio_row, labelled / row_nodes):
            errors.append("ego=%s labelled_node_ratio 不一致" % row.get("ego"))
        if not (0 <= ratio <= 1) or largest > row_nodes:
            errors.append("ego=%s 最大社区字段越界" % row.get("ego"))
        if avg_size <= 0 or singleton_ratio < 0 or singleton_ratio > 1:
            errors.append("ego=%s 平均大小或单节点比例异常" % row.get("ego"))
        if not (0 <= nmi <= 1) or not (-1 <= modularity <= 1):
            errors.append("ego=%s NMI/modularity 越界" % row.get("ego"))
        ego_largest.append(ratio)
        ego_labelled_ratio.append(labelled_ratio_row)

    louvain = summary.get("louvain") or {}
    if louvain.get("stability_type") != "random_seed":
        errors.append("Facebook Louvain 必须标记为 random_seed 随机稳定性实验")
    if louvain.get("random_seed_supported") is not True:
        errors.append("Facebook Louvain 必须记录 random_seed_supported=true")
    if louvain.get("seed_count") != 10:
        errors.append("Facebook Louvain seed_count 必须为 10")

    if len(stability_rows) != 10:
        errors.append("%s 必须有 10 个种子行，实际 %d 行" % (
            FACEBOOK_STABILITY_CSV, len(stability_rows)
        ))
    seeds = []
    largest_values = []
    modularity_values = []
    for index, row in enumerate(stability_rows, start=1):
        try:
            seed = as_int(row, "seed")
            row_nodes = as_int(row, "nodes")
            row_edges = as_int(row, "edges")
            communities = as_int(row, "communities")
            largest = as_int(row, "largest_community")
            ratio = as_float(row, "largest_community_ratio")
            avg_size = as_float(row, "average_community_size")
            singleton_ratio = as_float(row, "singleton_community_ratio")
            modularity = as_float(row, "modularity")
        except (ValueError, KeyError) as exc:
            errors.append("%s 第 %d 行异常：%s" % (FACEBOOK_STABILITY_CSV, index, exc))
            continue

        seeds.append(seed)
        largest_values.append(ratio)
        modularity_values.append(modularity)
        if row_nodes != nodes or row_edges != edges:
            errors.append("seed=%s 图规模与汇总不一致" % seed)
        if communities <= 0 or largest <= 0 or largest > nodes:
            errors.append("seed=%s 社区数或最大社区节点数异常" % seed)
        if not close(ratio, largest / nodes):
            errors.append("seed=%s largest_community_ratio 与节点数不一致" % seed)
        if not close(avg_size, nodes / communities):
            errors.append("seed=%s average_community_size 不一致" % seed)
        if not (0 <= singleton_ratio <= 1) or not (-1 <= modularity <= 1):
            errors.append("seed=%s singleton_ratio/modularity 越界" % seed)

    if seeds and sorted(seeds) != list(range(1, 11)):
        errors.append("Facebook Louvain 种子必须恰好为 1—10")

    if len(pairwise_rows) != 45:
        errors.append("%s 应有 C(10,2)=45 对 NMI，实际 %d 行" % (
            FACEBOOK_PAIRWISE_CSV, len(pairwise_rows)
        ))

    pair_values = []
    pair_keys = set()
    for index, row in enumerate(pairwise_rows, start=1):
        try:
            seed_a = as_int(row, "seed_a")
            seed_b = as_int(row, "seed_b")
            score = as_float(row, "nmi")
        except (ValueError, KeyError) as exc:
            errors.append("%s 第 %d 行异常：%s" % (FACEBOOK_PAIRWISE_CSV, index, exc))
            continue
        if not (1 <= seed_a < seed_b <= 10):
            errors.append("%s 第 %d 行种子对非法" % (FACEBOOK_PAIRWISE_CSV, index))
        key = (seed_a, seed_b)
        if key in pair_keys:
            errors.append("Facebook 两两 NMI 存在重复种子对 %s" % (key,))
        pair_keys.add(key)
        if not (0 <= score <= 1):
            errors.append("Facebook 两两 NMI 越界：%s" % score)
        pair_values.append(score)

    pairwise_summary = louvain.get("pairwise_nmi") or {}
    if pairwise_summary.get("available") is not True:
        errors.append("facebook_community_summary.louvain.pairwise_nmi.available 必须为 true")
    if pairwise_values := pair_values:
        expected_pair_stats = {
            "min": min(pair_values),
            "mean": mean(pair_values),
            "max": max(pair_values),
        }
        for key, expected in expected_pair_stats.items():
            actual = pairwise_summary.get(key)
            if actual is None or not close(actual, expected, 1e-3):
                errors.append(
                    "Facebook pairwise_nmi.%s=%s 与 CSV 重算值 %.6f 不一致"
                    % (key, actual, expected)
                )

    largest_stats = louvain.get("largest_community_ratio") or {}
    if largest_values:
        for key, expected in (
            ("min", min(largest_values)),
            ("mean", mean(largest_values)),
            ("max", max(largest_values)),
        ):
            if largest_stats.get(key) is None or not close(
                largest_stats.get(key), expected, 1e-3
            ):
                errors.append("Facebook largest_community_ratio.%s 与 CSV 不一致" % key)
        if not close(summary.get("largest_community_ratio"), mean(largest_values), 1e-3):
            errors.append("Facebook 顶层 largest_community_ratio 应等于各种子均值")

    ego_aggregate = summary.get("ego_aggregate") or {}
    if ego_largest and not close(
        ego_aggregate.get("mean_largest_community_ratio"), mean(ego_largest), 1e-3
    ):
        errors.append("ego_aggregate.mean_largest_community_ratio 与 ego CSV 不一致")
    if ego_labelled_ratio and not close(
        ego_aggregate.get("mean_labelled_node_ratio"), mean(ego_labelled_ratio), 1e-3
    ):
        errors.append("ego_aggregate.mean_labelled_node_ratio 与 ego CSV 不一致")

    details["facebook"] = {
        "ego_count": len(ego_rows),
        "louvain_seed_rows": len(stability_rows),
        "pairwise_rows": len(pairwise_rows),
        "mean_largest_community_ratio": mean(largest_values),
        "pairwise_nmi_mean": mean(pair_values),
    }


def validate_lpa(root, errors, details):
    summary_path = Path(root) / "results" / LPA_SUMMARY
    if not summary_path.is_file():
        errors.append("缺少 results/%s" % LPA_SUMMARY)
        return

    summary = load_json_or_error(root, "results/" + LPA_SUMMARY, errors)
    if summary is None:
        return

    repeat = summary.get("repeat")
    if repeat != LPA_REQUIRED_RUNS:
        errors.append(
            "LPA summary.repeat 必须恰好为 %d，实际为 %r；不允许 repeat=1 跳过稳定性验证"
            % (LPA_REQUIRED_RUNS, repeat)
        )

    if summary.get("graph_type") != LPA_GRAPH_TYPE:
        errors.append(
            "LPA summary.graph_type 必须为 %s，实际为 %r"
            % (LPA_GRAPH_TYPE, summary.get("graph_type"))
        )
    if summary.get("edge_processing") != LPA_EDGE_PROCESSING:
        errors.append("LPA summary.edge_processing 未记录无向简单投影处理方式")
    if summary.get("unordered_endpoint_pairs_canonicalized") is not True:
        errors.append("LPA summary 必须声明端点已规范为无序对")
    if summary.get("reciprocal_edges_collapsed") is not True:
        errors.append("LPA summary 必须声明互惠边已合并")
    if summary.get("self_loops_removed") is not True:
        errors.append("LPA summary 必须声明自环已删除")
    if summary.get("stability_type") != "deterministic_repeat":
        errors.append("LPA summary 必须标记 stability_type=deterministic_repeat")
    if summary.get("random_seed_supported") is not False:
        errors.append("GraphFrames LPA 必须记录 random_seed_supported=false")

    diagnostics = load_json_or_error(root, "results/" + LPA_DIAGNOSTICS, errors)
    stability_rows = read_csv_or_error(root, "results/" + LPA_STABILITY_CSV, errors)
    pairwise_rows = read_csv_or_error(root, "results/" + LPA_PAIRWISE_CSV, errors)
    components_path = Path(root) / "results" / LPA_COMPONENTS_JSON
    if components_path.is_file():
        components_summary = load_json_or_error(
            root, "results/" + LPA_COMPONENTS_JSON, errors
        )
    else:
        components_summary = None
        errors.append("缺少 results/%s，无法交叉核对无向简单投影边数" % LPA_COMPONENTS_JSON)

    if diagnostics is not None:
        if diagnostics.get("repeat") != LPA_REQUIRED_RUNS:
            errors.append(
                "LPA diagnostics.repeat 必须恰好为 %d，实际为 %r"
                % (LPA_REQUIRED_RUNS, diagnostics.get("repeat"))
            )
        if diagnostics.get("graph_type") != LPA_GRAPH_TYPE:
            errors.append("LPA diagnostics.graph_type 与无向简单投影口径不一致")
        if diagnostics.get("edge_processing") != LPA_EDGE_PROCESSING:
            errors.append("LPA diagnostics.edge_processing 未记录无向简单投影处理方式")
        if diagnostics.get("unordered_endpoint_pairs_canonicalized") is not True:
            errors.append("LPA diagnostics 必须声明端点已规范为无序对")
        if diagnostics.get("reciprocal_edges_collapsed") is not True:
            errors.append("LPA diagnostics 必须声明互惠边已合并")
        if diagnostics.get("self_loops_removed") is not True:
            errors.append("LPA diagnostics 必须声明自环已删除")
        if diagnostics.get("stability_type") != "deterministic_repeat":
            errors.append("LPA diagnostics 必须标记 deterministic_repeat，不能写成随机稳定性")
        if diagnostics.get("random_seed_supported") is not False:
            errors.append("LPA diagnostics.random_seed_supported 必须为 false")
        if diagnostics.get("random_stability_claimed") is not False:
            errors.append("LPA diagnostics.random_stability_claimed 必须为 false")

    if stability_rows is None or pairwise_rows is None:
        details["lpa"] = {
            "repeat": repeat,
            "required_runs": LPA_REQUIRED_RUNS,
            "pairwise_required": True,
        }
        return

    if len(stability_rows) != LPA_REQUIRED_RUNS:
        errors.append("LPA stability CSV 必须恰好有 %d 行，实际 %d 行" % (
            LPA_REQUIRED_RUNS, len(stability_rows)
        ))

    run_values = []
    edge_values = []
    communities = []
    ratios = []
    singleton_ratios = []
    for index, row in enumerate(stability_rows, start=1):
        try:
            run_no = as_int(row, "run")
            nodes = as_int(row, "nodes")
            edges = as_int(row, "edges")
            community_count = as_int(row, "communities")
            largest = as_int(row, "largest_community")
            ratio = as_float(row, "largest_ratio")
            avg_size = as_float(row, "average_community_size")
            singleton_ratio = as_float(row, "singleton_community_ratio")
        except (ValueError, KeyError) as exc:
            errors.append("LPA stability 第 %d 行异常：%s" % (index, exc))
            continue

        run_values.append(run_no)
        edge_values.append(edges)
        if row.get("graph_type") != LPA_GRAPH_TYPE:
            errors.append("LPA run=%s graph_type 必须为 %s" % (run_no, LPA_GRAPH_TYPE))
        if row.get("edge_processing") != LPA_EDGE_PROCESSING:
            errors.append("LPA run=%s edge_processing 与无向简单投影不一致" % run_no)
        if not close(ratio, largest / nodes):
            errors.append("LPA run=%s largest_ratio 不一致" % run_no)
        if not close(avg_size, nodes / community_count):
            errors.append("LPA run=%s average_community_size 不一致" % run_no)
        if not (0 <= singleton_ratio <= 1):
            errors.append("LPA run=%s singleton_community_ratio 越界" % run_no)
        communities.append(community_count)
        ratios.append(ratio)
        singleton_ratios.append(singleton_ratio)

    if run_values and set(run_values) != LPA_EXPECTED_RUNS:
        errors.append(
            "LPA stability CSV 的 run 必须恰好为 1—%d，实际为 %s"
            % (LPA_REQUIRED_RUNS, sorted(run_values))
        )

    if edge_values:
        projected_edges = edge_values[0]
        if projected_edges <= 0 or any(value != projected_edges for value in edge_values):
            errors.append("LPA 各轮无向简单投影边数缺失或不一致")
        if summary.get("edges") is not None and not close(summary.get("edges"), projected_edges):
            errors.append("LPA summary.edges 与 stability CSV 不一致")
        if diagnostics is not None and diagnostics.get("edges") is not None:
            if not close(diagnostics.get("edges"), projected_edges):
                errors.append("LPA diagnostics.edges 与 stability CSV 不一致")
        if components_summary is not None:
            expected_edges = components_summary.get("undirected_projection_edges")
            if expected_edges is None:
                errors.append(
                    "%s 缺少 undirected_projection_edges，无法核对 LPA 投影口径"
                    % LPA_COMPONENTS_JSON
                )
            elif not close(expected_edges, projected_edges):
                errors.append(
                    "LPA 无向简单投影边数 %d 与连通性结果的 %s 不一致；"
                    "请检查是否未按无序端点对去重或未删除自环"
                    % (projected_edges, expected_edges)
                )

    if len(pairwise_rows) != LPA_EXPECTED_PAIRS:
        errors.append("LPA 两两 NMI 必须恰好为 C(5,2)=%d 行，实际 %d 行" % (
            LPA_EXPECTED_PAIRS, len(pairwise_rows)
        ))

    pair_values = []
    pair_keys = set()
    for index, row in enumerate(pairwise_rows, start=1):
        try:
            run_a = as_int(row, "run_a")
            run_b = as_int(row, "run_b")
            score = as_float(row, "nmi")
        except (ValueError, KeyError) as exc:
            errors.append("LPA pairwise 第 %d 行异常：%s" % (index, exc))
            continue

        if not (1 <= run_a < run_b <= LPA_REQUIRED_RUNS):
            errors.append(
                "LPA pairwise 第 %d 行运行对非法：(%s,%s)；要求 a<b 且位于 1—%d"
                % (index, run_a, run_b, LPA_REQUIRED_RUNS)
            )
        key = (run_a, run_b)
        if key in pair_keys:
            errors.append("LPA pairwise 存在重复运行对 %s" % (key,))
        pair_keys.add(key)
        if row.get("graph_type") != LPA_GRAPH_TYPE:
            errors.append("LPA pairwise 第 %d 行 graph_type 不一致" % index)
        if not (0 <= score <= 1):
            errors.append("LPA pairwise NMI 越界：%s" % score)
        pair_values.append(score)

    if pair_keys and pair_keys != LPA_EXPECTED_PAIR_KEYS:
        missing_pairs = sorted(LPA_EXPECTED_PAIR_KEYS - pair_keys)
        extra_pairs = sorted(pair_keys - LPA_EXPECTED_PAIR_KEYS)
        errors.append(
            "LPA pairwise 运行对不是固定的 10 对；缺少 %s，多出 %s"
            % (missing_pairs, extra_pairs)
        )

    diag_pairwise = (diagnostics or {}).get("pairwise_nmi") or {}
    summary_pairwise = summary.get("pairwise_nmi") or {}
    for name, payload in (("diagnostics", diag_pairwise), ("summary", summary_pairwise)):
        if payload.get("available") is not True or payload.get("pairs") != LPA_EXPECTED_PAIRS:
            errors.append(
                "LPA %s.pairwise_nmi 必须声明 available=true 且 pairs=%d"
                % (name, LPA_EXPECTED_PAIRS)
            )

    if pair_values and len(pair_values) == LPA_EXPECTED_PAIRS:
        for key, expected in (
            ("min", min(pair_values)),
            ("mean", mean(pair_values)),
            ("max", max(pair_values)),
        ):
            if not close(diag_pairwise.get(key), expected, 1e-3):
                errors.append("LPA diagnostics pairwise %s 与 CSV 不一致" % key)
            if not close(summary_pairwise.get(key), expected, 1e-3):
                errors.append("LPA summary pairwise %s 与 CSV 不一致" % key)

    if communities and len(communities) == LPA_REQUIRED_RUNS:
        if int(summary.get("communities_min", -1)) != min(communities):
            errors.append("LPA summary.communities_min 与 CSV 不一致")
        if int(summary.get("communities_max", -1)) != max(communities):
            errors.append("LPA summary.communities_max 与 CSV 不一致")
        if not close(summary.get("largest_ratio_min"), min(ratios), 1e-3):
            errors.append("LPA summary.largest_ratio_min 与 CSV 不一致")
        if not close(summary.get("largest_ratio_max"), max(ratios), 1e-3):
            errors.append("LPA summary.largest_ratio_max 与 CSV 不一致")

    details["lpa"] = {
        "repeat": repeat,
        "required_runs": LPA_REQUIRED_RUNS,
        "pairwise_rows": len(pairwise_rows),
        "expected_pairs": LPA_EXPECTED_PAIRS,
        "pairwise_nmi_mean": mean(pair_values),
        "singleton_ratio_mean": mean(singleton_ratios),
        "graph_type": summary.get("graph_type"),
        "edges": edge_values[0] if edge_values else summary.get("edges"),
    }


def validate_project(root=PROJECT_ROOT):
    errors = []
    details = {}

    required = [
        "results/" + FACEBOOK_SUMMARY,
        "results/" + FACEBOOK_EGO_CSV,
        "results/" + FACEBOOK_STABILITY_CSV,
        "results/" + FACEBOOK_PAIRWISE_CSV,
        "figures/facebook_community_stability.png",
    ]
    for relative_path in required:
        if not (Path(root) / relative_path).is_file():
            errors.append("缺少必交文件 %s" % relative_path)

    if not any(error.startswith("缺少必交文件") for error in errors):
        validate_facebook(root, errors, details)

    # LPA 是乙任务的一部分；当前 e1 结果按 5 次确定性复现验收。
    if (Path(root) / "results" / LPA_SUMMARY).is_file():
        validate_lpa(root, errors, details)
    else:
        errors.append("缺少 results/%s" % LPA_SUMMARY)

    return errors, details


def main():
    errors, details = validate_project(PROJECT_ROOT)
    if errors:
        print("社区结果校验 FAIL：")
        for error in errors:
            print("  - " + error)
        return 1

    print("社区结果校验 PASS")
    for dataset, info in details.items():
        print("  %s: %s" % (dataset, json.dumps(info, ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
