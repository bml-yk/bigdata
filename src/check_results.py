# -*- coding: utf-8 -*-
"""
check_results.py —— 全项目结果一键验收。

用法：
    .venv\\Scripts\\python.exe src\\check_results.py

脚本读取现有结果文件，不重跑高成本分析。每一项输出 PASS / FAIL；
最终结果写入 results/final_acceptance.json，存在失败时返回退出码 1。
"""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EXPECTED, PROJECT_ROOT, RESULTS  # noqa: E402


ABS_PATH_PATTERNS = (
    re.compile(r"(?<![\w])(?:[A-Za-z]:[\\/][^\"'\s,;，。]*)"),
    re.compile(r"(?<![\w:/])/(?:Users|home|tmp|var|mnt|opt)/[^\"'\s,;，。]*"),
)

GRAPH_TYPE_FILES = {
    "facebook": {
        "results/facebook_summary.json": "undirected",
        "results/facebook_degree_summary.json": "undirected",
        "results/facebook_components_summary.json": "undirected",
        "results/facebook_kcore_summary.json": "undirected_projection",
        "results/facebook_warehouse_summary.json": "undirected",
        "results/topn_consistency.json": "undirected",
        "results/dashboard_data_quality_contract.json": "undirected",
    },
    "livejournal": {
        "results/livejournal_summary.json": "directed",
        "results/livejournal_components_summary.json": "directed",
        "results/livejournal_e1_summary.json": "directed",
        "results/livejournal_e1_components_summary.json": "directed",
        "results/livejournal_e1_kcore_summary.json": "undirected_projection",
        "results/livejournal_e1_lpa_summary.json": "undirected_projection",
        "results/livejournal_e1_lpa_diagnostics.json": "undirected_projection",
        "results/livejournal_degree_summary.json": "directed",
        "results/livejournal_warehouse_summary.json": "directed",
    },
}

CURRENT_REQUIRED_RESULTS = [
    "results/facebook_summary.json",
    "results/facebook_warehouse_summary.json",
    "results/facebook_warehouse_top20.csv",
    "results/facebook_degree_summary.json",
    "results/facebook_degree_dist.csv",
    "results/facebook_top20.csv",
    "results/facebook_components_summary.json",
    "results/facebook_components_sizes.csv",
    "results/facebook_kcore_summary.json",
    "results/facebook_kcore_sizes.csv",
    "results/facebook_circles_summary.json",
    "results/facebook_circles_nmi.csv",
    "results/facebook_community_summary.json",
    "results/facebook_louvain_stability.csv",
    "results/facebook_stability_pairwise_nmi.csv",
    "results/facebook_scale_localall.csv",
    "results/facebook_rdd_top10.csv",
    "results/facebook_dataframe_top10.csv",
    "results/topn_consistency.json",
    "results/dashboard_data_quality_contract.json",
    "results/connectivity_validation.json",
    "results/livejournal_summary.json",
    "results/livejournal_warehouse_summary.json",
    "results/livejournal_warehouse_top20.csv",
    "results/livejournal_components_summary.json",
    "results/livejournal_components_sizes.csv",
    "results/livejournal_e1_summary.json",
    "results/livejournal_e1_components_summary.json",
    "results/livejournal_e1_components_sizes.csv",
    "results/livejournal_e1_kcore_summary.json",
    "results/livejournal_e1_kcore_sizes.csv",
    "results/livejournal_e1_lpa_summary.json",
    "results/livejournal_e1_lpa_diagnostics.json",
    "results/livejournal_e1_lpa_stability.csv",
    "results/livejournal_e1_lpa_pairwise_nmi.csv",
    "results/livejournal_e1_lpa_communities.csv",
    "results/livejournal_scale_localall.csv",
    "results/livejournal_degree_summary.json",
    "results/livejournal_degree_dist_in.csv",
    "results/livejournal_degree_dist_out.csv",
    "results/livejournal_top20.csv",
    "results/livejournal_pagerank_scale_local1.csv",
    "results/livejournal_pagerank_scale_local4.csv",
    "results/livejournal_pagerank_scale_localall.csv",
    "results/livejournal_pagerank_parallel.csv",
    "results/livejournal_pagerank_shuffle.csv",
    "results/livejournal_pagerank_scale_summary.json",
]

CURRENT_REQUIRED_FIGURES = [
    "figures/facebook_degree_dist.png",
    "figures/facebook_components.png",
    "figures/facebook_circles_nmi.png",
    "figures/facebook_community_stability.png",
    "figures/facebook_scale.png",
    "figures/livejournal_components.png",
    "figures/livejournal_e1_components.png",
    "figures/livejournal_e1_community_sizes.png",
    "figures/livejournal_scale.png",
    "figures/livejournal_degree_dist.png",
    "figures/livejournal_pagerank_scale.png",
    "figures/livejournal_pagerank_shuffle.png",
]

ISSUE2_FILES = [
    "results/livejournal_degree_summary.json",
    "results/livejournal_degree_dist_in.csv",
    "results/livejournal_degree_dist_out.csv",
    "results/livejournal_top20.csv",
    "figures/livejournal_degree_dist.png",
]

PAGERANK_SCALE_FILES = {
    "local[1]": "results/livejournal_pagerank_scale_local1.csv",
    "local[4]": "results/livejournal_pagerank_scale_local4.csv",
    "local[*]": "results/livejournal_pagerank_scale_localall.csv",
}
PAGERANK_PARALLEL_CSV = "results/livejournal_pagerank_parallel.csv"
PAGERANK_SHUFFLE_CSV = "results/livejournal_pagerank_shuffle.csv"
PAGERANK_SUMMARY_JSON = "results/livejournal_pagerank_scale_summary.json"
PAGERANK_RUN_COLUMNS = {
    "experiment", "dataset", "scope", "master", "parallelism",
    "shuffle_partitions", "max_iter", "reset_probability", "driver_memory",
    "frac", "edges", "nodes", "run", "startup_seconds",
    "prepare_seconds", "seconds", "edges_per_sec", "rank_sum",
    "max_pagerank", "rank_sum_error", "spark_version", "python_version",
}
PAGERANK_SCALE_FRACS = {0.05, 0.1, 0.25, 0.5, 1.0}
PAGERANK_SHUFFLE_PARTITIONS = {8, 32, 128, 400}
ISSUE5_FILES = [
    *PAGERANK_SCALE_FILES.values(),
    PAGERANK_PARALLEL_CSV,
    PAGERANK_SHUFFLE_CSV,
    PAGERANK_SUMMARY_JSON,
    "figures/livejournal_pagerank_scale.png",
    "figures/livejournal_pagerank_shuffle.png",
]

JSON_REQUIRED_FIELDS = {
    "results/facebook_summary.json": [
        "dataset", "tag", "graph_type", "sample_frac", "edges", "nodes",
        "max_degree", "avg_degree",
    ],
    "results/facebook_warehouse_summary.json": [
        "dataset", "tag", "graph_type", "nodes", "edges", "max_degree",
        "avg_degree", "degree_quantiles", "expected", "ads",
    ],
    "results/facebook_degree_summary.json": [
        "dataset", "graph_type", "edges", "nodes", "avg_degree",
        "max_degree", "degree_quantiles",
    ],
    "results/facebook_components_summary.json": [
        "dataset", "tag", "graph_type", "scope", "sample_frac", "nodes",
        "input_edges", "weak", "components_sizes_csv_layout",
    ],
    "results/facebook_kcore_summary.json": [
        "dataset", "tag", "graph_type", "scope", "nodes", "max_core",
        "max_core_nodes", "max_core_ratio", "level_counts",
        "core_number_sum_matches_nodes",
    ],
    "results/facebook_circles_summary.json": [
        "dataset", "scope", "egos", "mean_nmi", "mean_modularity",
        "ego_aggregate", "note",
    ],
    "results/facebook_community_summary.json": [
        "dataset", "scope", "nodes", "edges", "labelled_nodes",
        "labelled_node_ratio", "circles", "ego_aggregate", "louvain",
        "largest_community", "largest_community_ratio",
        "average_community_size", "singleton_community_ratio",
    ],
    "results/topn_consistency.json": [
        "dataset", "graph_type", "degree_mode", "topk", "rdd_rows",
        "dataframe_rows", "same_nodes", "same_degrees",
        "same_ranked_pairs", "rdd_edge_count", "dataframe_edge_count",
        "rdd_node_count", "dataframe_node_count",
    ],
    "results/dashboard_data_quality_contract.json": [
        "dataset", "panel", "graph_type", "topn_consistent", "top_nodes",
        "files",
    ],
    "results/connectivity_validation.json": [
        "all_passed", "small_graph", "datasets",
    ],
    "results/livejournal_summary.json": [
        "dataset", "tag", "sample_frac", "edges", "nodes", "min_id",
        "max_id", "ids_dense", "max_out_degree", "max_in_degree",
        "avg_out_degree",
    ],
    "results/livejournal_warehouse_summary.json": [
        "dataset", "tag", "graph_type", "nodes", "edges", "max_degree",
        "max_in_degree", "avg_degree", "degree_quantiles", "expected",
        "ads",
    ],
    "results/livejournal_components_summary.json": [
        "dataset", "tag", "graph_type", "scope", "sample_frac", "nodes",
        "input_edges", "directed_edges", "weak",
        "components_sizes_csv_layout",
    ],
    "results/livejournal_e1_summary.json": [
        "dataset", "tag", "graph_type", "sample_frac", "sample_mode",
        "edges", "nodes", "max_out_degree", "max_in_degree",
        "avg_out_degree",
    ],
    "results/livejournal_e1_components_summary.json": [
        "dataset", "tag", "graph_type", "scope", "sample_frac", "nodes",
        "input_edges", "directed_edges", "weak", "strong",
        "strong_over_weak", "components_sizes_csv_layout",
    ],
    "results/livejournal_e1_kcore_summary.json": [
        "dataset", "tag", "graph_type", "scope", "nodes", "max_core",
        "max_core_nodes", "max_core_ratio", "level_counts",
        "core_number_sum_matches_nodes",
    ],
    "results/livejournal_e1_lpa_summary.json": [
        "dataset", "scope", "sample_frac", "graph_type", "edge_processing",
        "unordered_endpoint_pairs_canonicalized", "reciprocal_edges_collapsed",
        "self_loops_removed", "edges", "max_iter", "repeat", "seed",
        "random_seed_supported", "stability_type", "nodes", "communities",
        "communities_min", "communities_max", "communities_std",
        "largest_community", "largest_ratio", "largest_ratio_min",
        "largest_ratio_max", "average_community_size",
        "singleton_community_ratio", "pairwise_nmi", "note",
    ],
    "results/livejournal_e1_lpa_diagnostics.json": [
        "dataset", "scope", "sample_frac", "algorithm", "graph_type",
        "edge_processing", "unordered_endpoint_pairs_canonicalized",
        "reciprocal_edges_collapsed", "self_loops_removed", "edges",
        "stability_type",
        "random_seed_supported", "random_stability_claimed", "repeat",
        "nodes", "communities", "pairwise_nmi", "interpretation",
    ],
    "results/livejournal_degree_summary.json": [
        "dataset", "graph_type", "scope", "sample_frac", "nodes", "edges",
        "avg_in_degree", "avg_out_degree", "max_in_degree", "max_out_degree",
        "in_degree_quantiles", "out_degree_quantiles", "head_ratio",
        "head_node_count", "head_edges", "head_edge_share", "share_method",
        "power_law_alpha", "power_law_xmin", "power_law_ks",
        "power_law_method", "top20_overlap_count", "in_out_asymmetry",
    ],
    "results/livejournal_pagerank_scale_summary.json": [
        "dataset", "workload", "scope", "parameters", "machine", "scale",
        "parallel", "shuffle", "scale_growth", "best_shuffle_partitions",
        "best_parallel_master", "conclusions",
    ],
}

DASHBOARD_PAGE_FILES = {
    ("facebook", "总览"): [
        "results/facebook_summary.json",
        "results/facebook_warehouse_summary.json",
    ],
    ("facebook", "度分布与 Top20"): [
        "results/facebook_degree_summary.json",
        "results/facebook_degree_dist.csv",
        "results/facebook_top20.csv",
    ],
    ("facebook", "连通性"): [
        "results/facebook_components_summary.json",
        "results/facebook_kcore_summary.json",
    ],
    ("facebook", "社区检测"): [
        "results/facebook_circles_summary.json",
        "results/facebook_circles_nmi.csv",
        "results/facebook_community_summary.json",
        "results/facebook_louvain_stability.csv",
        "results/facebook_stability_pairwise_nmi.csv",
    ],
    ("facebook", "规模性能"): ["results/facebook_scale_localall.csv"],
    ("livejournal", "总览"): [
        "results/livejournal_summary.json",
        "results/livejournal_warehouse_summary.json",
    ],
    ("livejournal", "度分布与 Top20"): [
        "results/livejournal_degree_summary.json",
        "results/livejournal_degree_dist_out.csv",
        "results/livejournal_top20.csv",
    ],
    ("livejournal", "连通性"): [
        "results/livejournal_components_summary.json",
        "results/livejournal_e1_components_summary.json",
        "results/livejournal_e1_kcore_summary.json",
    ],
    ("livejournal", "社区检测"): [
        "results/livejournal_e1_lpa_summary.json",
        "results/livejournal_e1_lpa_diagnostics.json",
        "results/livejournal_e1_lpa_stability.csv",
        "results/livejournal_e1_lpa_pairwise_nmi.csv",
    ],
    ("livejournal", "规模性能"): ["results/livejournal_scale_localall.csv"],
}

class Acceptance:
    def __init__(self):
        self.checks = []

    def run(self, name, function):
        try:
            passed, detail = function()
        except Exception as exc:  # 检查器自身异常也必须转换成可读的 FAIL
            status = "FAIL"
            passed, detail = False, "%s: %s" % (type(exc).__name__, exc)
        else:
            status = "PASS" if passed else "FAIL"
        print("%-4s %-34s %s" % (status, name, detail))
        self.checks.append({
            "name": name,
            "status": status,
            "passed": bool(passed),
            "detail": detail,
        })
        return passed

    @property
    def all_passed(self):
        return bool(self.checks) and all(
            item["status"] == "PASS" for item in self.checks
        )

    @property
    def gates_passed(self):
        return self.all_passed


def load_json(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError("缺少 %s" % relative_path)
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_csv(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError("缺少 %s" % relative_path)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def is_empty_value(value):
    """False 和 0 是有效结果；None、空字符串、空列表和空字典才是空值。"""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) == 0
    return False


def find_missing_fields(payload, fields):
    if not isinstance(payload, dict):
        return list(fields)
    return [field for field in fields if field not in payload]


def find_empty_fields(payload, fields):
    if not isinstance(payload, dict):
        return []
    return [
        field for field in fields
        if field in payload and is_empty_value(payload[field])
    ]


def check_required_files():
    missing_results = [
        path for path in CURRENT_REQUIRED_RESULTS
        if not (PROJECT_ROOT / path).is_file()
    ]
    missing_figures = [
        path for path in CURRENT_REQUIRED_FIGURES
        if not (PROJECT_ROOT / path).is_file()
    ]
    if missing_results or missing_figures:
        return False, "缺少结果 %s；缺少图 %s" % (
            missing_results, missing_figures
        )
    return True, "当前必交结果 %d 个、图表 %d 个均存在" % (
        len(CURRENT_REQUIRED_RESULTS), len(CURRENT_REQUIRED_FIGURES)
    )


def check_json_fields():
    errors = []
    checked = 0
    for relative_path, required_fields in JSON_REQUIRED_FIELDS.items():
        payload = load_json(relative_path)
        checked += 1
        missing = find_missing_fields(payload, required_fields)
        empty = find_empty_fields(payload, required_fields)
        if missing:
            errors.append("%s 缺字段 %s" % (relative_path, missing))
        if empty:
            errors.append("%s 字段为空 %s" % (relative_path, empty))
    if errors:
        return False, "；".join(errors)
    return True, "%d 个必交 JSON 的必填字段完整且非空" % checked


def check_scale(dataset):
    expected = EXPECTED[dataset]
    summary_path = "results/%s_summary.json" % dataset
    warehouse_path = "results/%s_warehouse_summary.json" % dataset
    summary = load_json(summary_path)
    warehouse = load_json(warehouse_path)

    observed = []
    for label, payload in (("summary", summary), ("warehouse", warehouse)):
        observed.append((label, int(payload["nodes"]), int(payload["edges"])))

    bad = [
        item for item in observed
        if item[1] != expected["nodes"] or item[2] != expected["edges"]
    ]
    if bad:
        return False, "期望 %s 节点 / %s 边；异常 %s" % (
            expected["nodes"], expected["edges"], bad
        )
    return True, "%s 节点 / %s 边（summary 与 warehouse 一致）" % (
        expected["nodes"], expected["edges"]
    )


def check_facebook_undirected():
    summary = load_json("results/facebook_summary.json")
    degree = load_json("results/facebook_degree_summary.json")
    consistency = load_json("results/topn_consistency.json")
    good = (
        summary.get("graph_type") == "undirected"
        and degree.get("graph_type") == "undirected"
        and consistency.get("graph_type") == "undirected"
        and consistency.get("degree_mode") == "both_endpoints_count_once"
        and int(degree.get("max_degree", -1)) == 1045
    )
    if not good:
        return False, "图类型或无向度口径不符"
    return True, "无向图；两个端点各计 1 度；最大无向度 1045"


def check_topn_consistency():
    rdd_rows = read_csv("results/facebook_rdd_top10.csv")
    dataframe_rows = read_csv("results/facebook_dataframe_top10.csv")
    consistency = load_json("results/topn_consistency.json")

    def pairs(rows):
        return [(int(row["node_id"]), int(row["degree"])) for row in rows]

    rdd_pairs = pairs(rdd_rows)
    dataframe_pairs = pairs(dataframe_rows)
    evidence = (
        consistency.get("same_nodes") is True
        and consistency.get("same_degrees") is True
        and consistency.get("same_ranked_pairs") is True
        and consistency.get("rdd_rows") == 10
        and consistency.get("dataframe_rows") == 10
        and not consistency.get("nodes_only_in_rdd")
        and not consistency.get("nodes_only_in_dataframe")
        and not consistency.get("different_degrees")
    )
    if len(rdd_pairs) != 10 or len(dataframe_pairs) != 10:
        return False, "RDD 或 DataFrame 结果不是 10 行"
    if rdd_pairs != dataframe_pairs or not evidence:
        return False, "Top10 不一致：RDD=%s，DataFrame=%s" % (
            rdd_pairs, dataframe_pairs
        )
    return True, "10 个节点、度数及顺序完全一致；最高度节点 %d=%d" % rdd_pairs[0]


def degree_contract_errors(dataset, fieldnames):
    """检查字段命名能否明确区分无向度与有向入度/出度。"""
    names = set(fieldnames)
    errors = []
    if dataset == "facebook":
        forbidden = sorted(
            name for name in names
            if name in {
                "in_degree", "out_degree", "avg_in_degree", "avg_out_degree",
                "max_in_degree", "max_out_degree",
                "in_degree_quantiles", "out_degree_quantiles",
            }
        )
        if forbidden:
            errors.append("Facebook 出现非无向字段 %s" % forbidden)
        if not any(
            name in {"degree", "avg_degree", "max_degree"} for name in names
        ):
            errors.append("Facebook 缺少无向 degree 字段")
    else:
        has_in = any("in_degree" in name for name in names)
        has_out = any(
            name in {"max_degree", "avg_degree"} or "out_degree" in name
            for name in names
        )
        if not has_in:
            errors.append("LiveJournal 缺少入度字段")
        if not has_out:
            errors.append("LiveJournal 缺少出度字段")
    return errors


def check_degree_contracts():
    errors = []
    facebook_json = [
        "results/facebook_summary.json",
        "results/facebook_degree_summary.json",
        "results/facebook_warehouse_summary.json",
    ]
    for path in facebook_json:
        errors.extend(
            "%s：%s" % (path, message)
            for message in degree_contract_errors(
                "facebook", load_json(path).keys()
            )
        )

    facebook_csv = [
        "results/facebook_degree_dist.csv",
        "results/facebook_top20.csv",
        "results/facebook_warehouse_top20.csv",
        "results/facebook_rdd_top10.csv",
        "results/facebook_dataframe_top10.csv",
    ]
    for path in facebook_csv:
        rows = read_csv(path)
        headers = list(rows[0].keys()) if rows else []
        errors.extend(
            "%s：%s" % (path, message)
            for message in degree_contract_errors("facebook", headers)
        )
        if "degree" not in headers:
            errors.append("%s 缺少 degree 列" % path)

    livejournal_json = [
        "results/livejournal_summary.json",
        "results/livejournal_degree_summary.json",
        "results/livejournal_warehouse_summary.json",
        "results/livejournal_e1_summary.json",
    ]
    for path in livejournal_json:
        errors.extend(
            "%s：%s" % (path, message)
            for message in degree_contract_errors(
                "livejournal", load_json(path).keys()
            )
        )

    if errors:
        return False, "；".join(errors)
    return True, "Facebook 统一使用无向 degree；LiveJournal 区分入度与出度"


def component_csv_totals(rows, kind):
    """返回某类分量在聚合 CSV 中的节点总数和重新计算值。"""
    selected = [row for row in rows if row.get("kind") == kind]
    node_total = sum(int(row["node_count"]) for row in selected)
    derived = sum(
        int(row["component_size"]) * int(row["component_count"])
        for row in selected
    )
    return node_total, derived, len(selected)


def check_component_sums():
    errors = []
    component_specs = [
        (
            "results/facebook_components_summary.json",
            "results/facebook_components_sizes.csv",
            ["weak"],
        ),
        (
            "results/livejournal_components_summary.json",
            "results/livejournal_components_sizes.csv",
            ["weak"],
        ),
        (
            "results/livejournal_e1_components_summary.json",
            "results/livejournal_e1_components_sizes.csv",
            ["weak", "strong"],
        ),
    ]
    for summary_path, csv_path, kinds in component_specs:
        summary = load_json(summary_path)
        rows = read_csv(csv_path)
        nodes = int(summary["nodes"])
        for kind in kinds:
            reported, derived, count = component_csv_totals(rows, kind)
            if count == 0:
                errors.append("%s 缺少 %s 分量行" % (csv_path, kind))
            if reported != nodes or derived != nodes:
                errors.append(
                    "%s 的 %s 节点和 %d/%d 不等于 %d"
                    % (csv_path, kind, reported, derived, nodes)
                )
            stats = summary.get(kind)
            if isinstance(stats, dict):
                if stats.get("component_size_sum") not in (None, nodes):
                    errors.append(
                        "%s 的 %s.component_size_sum 与 nodes 不一致"
                        % (summary_path, kind)
                    )
                if stats.get("size_sum_matches_nodes") is False:
                    errors.append(
                        "%s 的 %s.size_sum_matches_nodes 为 false"
                        % (summary_path, kind)
                    )

    kcore_specs = [
        (
            "results/facebook_kcore_summary.json",
            "results/facebook_kcore_sizes.csv",
        ),
        (
            "results/livejournal_e1_kcore_summary.json",
            "results/livejournal_e1_kcore_sizes.csv",
        ),
    ]
    for summary_path, csv_path in kcore_specs:
        summary = load_json(summary_path)
        rows = read_csv(csv_path)
        nodes = int(summary["nodes"])
        total = sum(int(row["node_count"]) for row in rows)
        if total != nodes or summary.get("core_number_sum_matches_nodes") is not True:
            errors.append(
                "%s 的 k-core 节点和 %d 不等于 %d" % (csv_path, total, nodes)
            )

    if errors:
        return False, "；".join(errors)
    return True, "分量与 k-core 各层的节点规模之和均等于对应节点数"


def evaluate_page_completeness(root, page_files=None):
    root = Path(root)
    page_files = DASHBOARD_PAGE_FILES if page_files is None else page_files
    missing_pages = []
    for (dataset, page), files in page_files.items():
        missing = [path for path in files if not (root / path).is_file()]
        if missing:
            missing_pages.append("%s/%s 缺 %s" % (dataset, page, missing))
    return missing_pages


def check_page_completeness():
    missing = evaluate_page_completeness(PROJECT_ROOT)
    if missing:
        return False, "；".join(missing)
    return True, "Facebook / LiveJournal 共 %d 个页面的当前所需文件齐全" % len(
        DASHBOARD_PAGE_FILES
    )


def check_issue2_completion():
    missing = [
        path for path in ISSUE2_FILES if not (PROJECT_ROOT / path).is_file()
    ]
    if missing:
        return False, "Issue #2 缺少必交文件 %s" % missing

    summary = load_json("results/livejournal_degree_summary.json")
    required_fields = [
        "dataset", "graph_type", "sample_frac", "scope", "nodes", "edges",
        "avg_in_degree", "avg_out_degree", "max_in_degree", "max_out_degree",
        "in_degree_quantiles", "out_degree_quantiles", "head_ratio",
        "head_node_count", "head_edges", "head_edge_share", "share_method",
        "power_law_alpha", "power_law_xmin", "power_law_ks",
        "power_law_method", "top20_overlap_count", "in_out_asymmetry",
    ]
    errors = []
    missing_fields = find_missing_fields(summary, required_fields)
    empty_fields = find_empty_fields(summary, required_fields)
    if missing_fields:
        errors.append("缺少字段 %s" % missing_fields)
    if empty_fields:
        errors.append("字段为空 %s" % empty_fields)

    if summary.get("graph_type") != "directed":
        errors.append("graph_type 必须为 directed")
    if summary.get("scope") != "full":
        errors.append("LiveJournal 正式度分析必须标明 scope=full")
    if load_json("results/livejournal_summary.json").get("graph_type") != "directed":
        errors.append("livejournal_summary.json 缺少 graph_type=directed")

    numeric_positive = ("power_law_alpha", "power_law_xmin", "head_ratio")
    for field in numeric_positive:
        value = summary.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            errors.append("%s 必须是正的有限数值" % field)

    if summary.get("share_method") != "exact_top_k":
        errors.append("share_method 必须为 exact_top_k")
    for field in ("power_law_ks", "head_edge_share"):
        value = summary.get(field)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            errors.append("%s 必须在 0 到 1 之间" % field)

    for relative_path, required_columns in (
        ("results/livejournal_degree_dist_in.csv", {"dataset", "degree", "node_count"}),
        ("results/livejournal_degree_dist_out.csv", {"dataset", "degree", "node_count"}),
    ):
        rows = read_csv(relative_path)
        headers = set(rows[0].keys()) if rows else set()
        if not rows or not required_columns.issubset(headers):
            errors.append("%s 为空或缺少必要列" % relative_path)

    top_rows = read_csv("results/livejournal_top20.csv")
    top_headers = set(top_rows[0].keys()) if top_rows else set()
    if not top_rows or "node_id" not in top_headers or not (
        "out_degree" in top_headers or "degree" in top_headers
    ):
        errors.append("results/livejournal_top20.csv 为空或缺少节点/度数")

    if errors:
        return False, "；".join(errors)
    return True, "LiveJournal 度分布、精确 Top-K 与幂律拟合字段完整"


def _group_rows(rows, fields):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        groups.setdefault(key, []).append(row)
    return groups


def _linear_percentile(values, percentile):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("无法计算空序列的分位数")
    position = (len(ordered) - 1) * percentile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return (
        ordered[lower] * (1.0 - fraction)
        + ordered[upper] * fraction
    )


def pagerank_group_stats(rows):
    """从原始耗时行重算中位数、总体标准差、线性 IQR 与原始耗时。"""
    values = [float(row["seconds"]) for row in rows]
    if not values:
        raise ValueError("PageRank 实验组没有原始耗时")
    mean = sum(values) / len(values)
    return {
        "repeats": len(values),
        "raw_seconds": [round(value, 2) for value in values],
        "median_seconds": round(statistics.median(values), 2),
        "std_seconds": round(
            math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)),
            2,
        ),
        "iqr_seconds": round(
            _linear_percentile(values, 0.75)
            - _linear_percentile(values, 0.25),
            2,
        ),
    }


def _matches_pagerank_stats(summary_item, stats):
    return (
        int(summary_item["repeats"]) == int(stats["repeats"])
        and abs(float(summary_item["median_seconds"])
                - float(stats["median_seconds"])) <= 0.011
        and abs(float(summary_item["std_seconds"])
                - float(stats["std_seconds"])) <= 0.011
        and abs(float(summary_item["iqr_seconds"])
                - float(stats["iqr_seconds"])) <= 0.011
        and len(summary_item.get("raw_seconds", [])) == len(stats["raw_seconds"])
        and all(
            abs(float(observed) - float(expected)) <= 0.011
            for observed, expected in zip(
                summary_item.get("raw_seconds", []), stats["raw_seconds"]
            )
        )
    )


def _expected_master_parallelism(master, effective_local_star):
    if master == "local[*]":
        return int(effective_local_star)
    match = re.fullmatch(r"local\[(\d+)\]", master)
    return int(match.group(1)) if match else None


def check_issue5_completion():
    missing = [
        path for path in ISSUE5_FILES if not (PROJECT_ROOT / path).is_file()
    ]
    if missing:
        return False, "Issue #5 缺少必交文件 %s" % missing

    summary = load_json(PAGERANK_SUMMARY_JSON)
    errors = []
    if summary.get("dataset") != "livejournal":
        errors.append("dataset 必须为 livejournal")
    if summary.get("workload") != "graphframes_page_rank":
        errors.append("workload 必须为 graphframes_page_rank")
    if summary.get("scope") != "mixed_full_and_physical_samples":
        errors.append("scope 必须标明全量与物理抽样混合口径")

    parameters = summary.get("parameters") or {}
    machine = summary.get("machine") or {}
    repeats_required = int(parameters.get("repeats", 0))
    max_iter = int(parameters.get("max_iter", 0))
    reset_probability = float(parameters.get("reset_probability", 0))
    driver_memory = str(parameters.get("driver_memory", ""))
    scale_partitions = int(parameters.get("scale_partitions", 0))
    parallel_partitions = int(parameters.get("parallel_partitions", 0))
    shuffle_frac = float(parameters.get("shuffle_frac", 0))
    effective_local_star = int(
        machine.get("local_star_effective_parallelism", 0)
    )
    logical_cpus = int(machine.get("logical_cpus", 0))
    if repeats_required < 3:
        errors.append("正式实验 repetitions 必须至少为 3")
    if max_iter <= 0 or not 0 < reset_probability < 1:
        errors.append("PageRank 迭代或 reset probability 参数非法")
    if not driver_memory or scale_partitions <= 0 or parallel_partitions <= 0:
        errors.append("driver memory 或 shuffle partitions 参数缺失")
    if effective_local_star <= 0 or effective_local_star > logical_cpus:
        errors.append("local[*] 有效并行度必须位于 1 到逻辑 CPU 数之间")

    csv_paths = {
        "local[1]": (PAGERANK_SCALE_FILES["local[1]"], "scale"),
        "local[4]": (PAGERANK_SCALE_FILES["local[4]"], "scale"),
        "local[*]": (PAGERANK_SCALE_FILES["local[*]"], "scale"),
        "parallel": (PAGERANK_PARALLEL_CSV, "parallel"),
        "shuffle": (PAGERANK_SHUFFLE_CSV, "shuffle"),
    }
    frames = {}
    for label, (relative_path, expected_experiment) in csv_paths.items():
        rows = read_csv(relative_path)
        frames[relative_path] = rows
        headers = set(rows[0]) if rows else set()
        missing_columns = sorted(PAGERANK_RUN_COLUMNS - headers)
        if missing_columns:
            errors.append("%s 缺少列 %s" % (relative_path, missing_columns))
            continue
        for line_no, row in enumerate(rows, start=2):
            prefix = "%s:%d" % (relative_path, line_no)
            if row["experiment"] != expected_experiment:
                errors.append("%s experiment 应为 %s" % (
                    prefix, expected_experiment
                ))
            if row["dataset"] != "livejournal":
                errors.append("%s dataset 应为 livejournal" % prefix)
            try:
                seconds = float(row["seconds"])
                edges = int(float(row["edges"]))
                nodes = int(float(row["nodes"]))
                run_no = int(float(row["run"]))
                partitions = int(float(row["shuffle_partitions"]))
                parallelism = int(float(row["parallelism"]))
                rank_sum = float(row["rank_sum"])
                rank_error = float(row["rank_sum_error"])
                max_pagerank = float(row["max_pagerank"])
                row_max_iter = int(float(row["max_iter"]))
                row_reset = float(row["reset_probability"])
            except (TypeError, ValueError) as exc:
                errors.append("%s 数值字段非法：%s" % (prefix, exc))
                continue
            if seconds <= 0 or edges <= 0 or nodes <= 0 or run_no <= 0:
                errors.append("%s 耗时、规模或 run 序号非法" % prefix)
            if partitions <= 0 or parallelism <= 0:
                errors.append("%s shuffle 分区或并行度非法" % prefix)
            if row_max_iter != max_iter:
                errors.append("%s max_iter 与汇总参数不一致" % prefix)
            if not math.isclose(
                row_reset, reset_probability, rel_tol=0.0, abs_tol=1e-12
            ):
                errors.append("%s reset_probability 与汇总参数不一致" % prefix)
            if row["driver_memory"] != driver_memory:
                errors.append("%s driver_memory 与汇总参数不一致" % prefix)
            if (
                not math.isfinite(rank_error)
                or not 0 <= rank_error <= 1e-3
                or abs(rank_sum - nodes) / max(nodes, 1) > 1e-3
            ):
                errors.append("%s PageRank 排名和误差超限" % prefix)
            if not math.isfinite(max_pagerank) or max_pagerank <= 0:
                errors.append("%s max_pagerank 非法" % prefix)
            expected_parallelism = _expected_master_parallelism(
                row["master"], effective_local_star
            )
            if expected_parallelism and parallelism != expected_parallelism:
                errors.append("%s parallelism 与 master 不一致" % prefix)
            expected_scope = (
                "full" if float(row["frac"]) >= 1.0 else "sample"
            )
            if row["scope"] != expected_scope:
                errors.append("%s scope 与 frac 不一致" % prefix)

    if errors:
        return False, "；".join(errors[:8])

    scale_frames = {
        master: frames[path] for master, path in PAGERANK_SCALE_FILES.items()
    }
    scale_groups = {}
    for master, rows in scale_frames.items():
        groups = _group_rows(rows, ("frac",))
        scale_groups[master] = groups
        for key, group in groups.items():
            if len(group) < repeats_required:
                errors.append("%s frac=%s 重复次数不足 %d" % (
                    master, key[0], repeats_required
                ))
            if len({row["edges"] for row in group}) != 1 or len(
                {row["nodes"] for row in group}
            ) != 1:
                errors.append("%s frac=%s 的节点或边数不一致" % (
                    master, key[0]
                ))
    localall_groups = scale_groups["local[*]"]
    observed_scale_fracs = {
        round(float(key[0]), 6) for key in localall_groups
    }
    if observed_scale_fracs != PAGERANK_SCALE_FRACS:
        errors.append("规模曲线比例应为 %s，实际为 %s" % (
            sorted(PAGERANK_SCALE_FRACS), sorted(observed_scale_fracs)
        ))
    if [round(float(value), 6) for value in parameters.get("scale_fracs", [])] != sorted(
        PAGERANK_SCALE_FRACS
    ):
        errors.append("summary.parameters.scale_fracs 与正式比例不一致")

    summary_scale = {
        round(float(item["frac"]), 6): item
        for item in summary.get("scale", [])
    }
    if set(summary_scale) != observed_scale_fracs:
        errors.append("summary.scale 与原始规模 CSV 比例不一致")
    for key, group in localall_groups.items():
        frac = round(float(key[0]), 6)
        stats = pagerank_group_stats(group)
        item = summary_scale.get(frac)
        if item is None:
            continue
        if int(item["edges"]) != int(group[0]["edges"]):
            errors.append("summary.scale frac=%s 边数不一致" % frac)
        if int(item["nodes"]) != int(group[0]["nodes"]):
            errors.append("summary.scale frac=%s 节点数不一致" % frac)
        if not _matches_pagerank_stats(item, stats):
            errors.append("summary.scale frac=%s 统计量与 CSV 重算不一致" % frac)
        if int(item["edges_per_sec"]) != int(
            int(group[0]["edges"]) / float(stats["median_seconds"])
        ):
            errors.append("summary.scale frac=%s 吞吐重算不一致" % frac)

    parallel_rows = frames[PAGERANK_PARALLEL_CSV]
    parallel_summary = {
        item["master"]: item for item in summary.get("parallel", [])
    }
    required_masters = ["local[1]", "local[4]", "local[*]"]
    if set(parallel_summary) != set(required_masters):
        errors.append("summary.parallel 必须包含三档 master")
    parallel_medians = {}
    for master in required_masters:
        match = [row for row in parallel_rows if row["master"] == master]
        groups = _group_rows(match, ("frac", "shuffle_partitions"))
        if len(groups) != 1:
            errors.append("%s 并行实验负载或分区组合不唯一" % master)
            continue
        group = next(iter(groups.values()))
        if len(group) < repeats_required:
            errors.append("%s 并行实验重复次数不足" % master)
        stats = pagerank_group_stats(group)
        item = parallel_summary.get(master)
        if item is None or not _matches_pagerank_stats(item, stats):
            errors.append("%s 并行统计量与 CSV 重算不一致" % master)
            continue
        parallel_medians[master] = stats["median_seconds"]
        if int(item["edges"]) != int(group[0]["edges"]):
            errors.append("%s 并行实验边数不一致" % master)
        if int(item["nodes"]) != int(group[0]["nodes"]):
            errors.append("%s 并行实验节点数不一致" % master)
        if int(item["parallelism"]) != int(group[0]["parallelism"]):
            errors.append("%s 并行度与 CSV 不一致" % master)
        if int(item["shuffle_partitions"]) != parallel_partitions or int(
            group[0]["shuffle_partitions"]
        ) != parallel_partitions:
            errors.append("%s 并行实验 shuffle 分区不一致" % master)

        # local[1] 与 local[4] 的 scale CSV 就是并行基线原始记录；
        # local[*] 的并行补测使用 32 分区，不能与 128 分区的规模曲线直接合并。
        scale_match = scale_frames.get(master) if master != "local[*]" else None
        if scale_match is not None:
            scale_stats = pagerank_group_stats(scale_match)
            if not _matches_pagerank_stats(scale_stats, stats):
                errors.append("%s 规模 CSV 与并行 CSV 原始耗时不一致" % master)

    if "local[1]" in parallel_medians:
        baseline = max(parallel_medians["local[1]"], 0.01)
        for master in required_masters:
            item = parallel_summary.get(master)
            median = parallel_medians.get(master)
            if item is None or median is None:
                continue
            expected_speedup = round(baseline / max(median, 0.01), 6)
            expected_efficiency = round(
                expected_speedup / int(item["parallelism"]), 6
            )
            if abs(float(item["speedup_vs_local1"]) - expected_speedup) > 1e-5:
                errors.append("%s speedup 与 CSV 重算不一致" % master)
            if abs(float(item["parallel_efficiency"]) - expected_efficiency) > 1e-5:
                errors.append("%s efficiency 与 CSV 重算不一致" % master)
        expected_best_master = min(
            parallel_medians, key=lambda key: parallel_medians[key]
        )
        if summary.get("best_parallel_master") != expected_best_master:
            errors.append("best_parallel_master 与 CSV 重算不一致")

    shuffle_rows = frames[PAGERANK_SHUFFLE_CSV]
    shuffle_groups = _group_rows(shuffle_rows, ("shuffle_partitions",))
    observed_shuffle = {
        int(key[0]) for key in shuffle_groups
    }
    if observed_shuffle != PAGERANK_SHUFFLE_PARTITIONS:
        errors.append("shuffle 调参档位应为 %s，实际为 %s" % (
            sorted(PAGERANK_SHUFFLE_PARTITIONS), sorted(observed_shuffle)
        ))
    if set(int(value) for value in parameters.get("shuffle_partitions", [])) != (
        observed_shuffle
    ):
        errors.append("summary.parameters.shuffle_partitions 与 CSV 不一致")
    summary_shuffle = {
        int(item["shuffle_partitions"]): item
        for item in summary.get("shuffle", [])
    }
    shuffle_medians = {}
    for key, group in shuffle_groups.items():
        partitions = int(key[0])
        if len(group) < repeats_required:
            errors.append("shuffle=%d 重复次数不足" % partitions)
        if any(
            row["master"] != "local[*]"
            or abs(float(row["frac"]) - shuffle_frac) > 1e-12
            for row in group
        ):
            errors.append("shuffle=%d master 或 frac 口径不一致" % partitions)
        stats = pagerank_group_stats(group)
        item = summary_shuffle.get(partitions)
        if item is None or not _matches_pagerank_stats(item, stats):
            errors.append("shuffle=%d 统计量与 CSV 重算不一致" % partitions)
            continue
        shuffle_medians[partitions] = stats["median_seconds"]
        if int(item["edges"]) != int(group[0]["edges"]):
            errors.append("shuffle=%d 边数不一致" % partitions)
        if int(item["nodes"]) != int(group[0]["nodes"]):
            errors.append("shuffle=%d 节点数不一致" % partitions)
    if shuffle_medians:
        expected_best_shuffle = min(
            shuffle_medians,
            key=lambda key: (shuffle_medians[key], key),
        )
        if int(summary.get("best_shuffle_partitions", -1)) != expected_best_shuffle:
            errors.append("best_shuffle_partitions 与 CSV 重算不一致")

    if len(summary.get("scale", [])) >= 2:
        first = summary["scale"][0]
        last = summary["scale"][-1]
        growth = summary.get("scale_growth") or {}
        expected_edge_ratio = round(
            int(last["edges"]) / max(int(first["edges"]), 1), 6
        )
        expected_time_ratio = round(
            float(last["median_seconds"])
            / max(float(first["median_seconds"]), 0.01),
            6,
        )
        peak = max(
            summary["scale"],
            key=lambda item: item.get("edges_per_sec") or 0,
        )
        if abs(float(growth["edge_ratio"]) - expected_edge_ratio) > 1e-5:
            errors.append("scale_growth.edge_ratio 与汇总重算不一致")
        if abs(float(growth["time_ratio"]) - expected_time_ratio) > 1e-5:
            errors.append("scale_growth.time_ratio 与汇总重算不一致")
        if int(growth["peak_edges_per_sec"]) != int(peak["edges_per_sec"]):
            errors.append("scale_growth.peak_edges_per_sec 重算不一致")
        if round(float(growth["peak_frac"]), 6) != round(
            float(peak["frac"]), 6
        ) or int(growth["peak_edges"]) != int(peak["edges"]):
            errors.append("scale_growth 峰值位置重算不一致")
        saturation_observed = bool(growth.get("saturation_observed"))
        if saturation_observed:
            if growth.get("saturation_frac") is None or (
                growth.get("saturation_edges") is None
            ):
                errors.append("已观察饱和平台时缺少 saturation 位置")
        elif (
            growth.get("saturation_frac") is not None
            or growth.get("saturation_edges") is not None
        ):
            errors.append("未观察饱和平台时不应记录 saturation 位置")

    conclusions = summary.get("conclusions") or []
    if not any("单机多核" in text for text in conclusions):
        errors.append("结论缺少 local[*] 为单机多核的边界说明")
    if effective_local_star < logical_cpus and not any(
        "亲和性" in text for text in conclusions
    ):
        errors.append("结论缺少 CPU 亲和性限载说明")
    growth = summary.get("scale_growth") or {}
    if growth.get("saturation_observed"):
        if not any("吞吐平台" in text for text in conclusions):
            errors.append("结论缺少饱和平台说明")
    elif not any("尚未观察到饱和平台" in text for text in conclusions):
        errors.append("结论必须明确测试区间尚未观察到饱和平台")

    if errors:
        return False, "；".join(errors[:8])
    return True, (
        "%d 档规模、3 档并行度和 %d 档 shuffle 均至少重复 %d 次；"
        "中位数、效率与最优分区和原始 CSV 重算一致"
        % (
            len(localall_groups),
            len(shuffle_groups),
            repeats_required,
        )
    )


def check_community_validation():
    import validate_community

    errors, details = validate_community.validate_project(PROJECT_ROOT)
    if errors:
        return False, "；".join(errors)
    return True, "Facebook 覆盖度、10 种子 Louvain 稳定性和确定性 LPA 指标一致"


def check_graph_types():
    errors = []
    for dataset, files in GRAPH_TYPE_FILES.items():
        for relative_path, expected in files.items():
            payload = load_json(relative_path)
            actual = payload.get("graph_type")
            if actual != expected:
                errors.append("%s=%s（期望 %s）" % (relative_path, actual, expected))
    if errors:
        return False, "；".join(errors)
    total = sum(len(files) for files in GRAPH_TYPE_FILES.values())
    return True, (
        "%d 个结果 JSON 的图类型正确"
        "（主结果：Facebook 无向 / LiveJournal 有向；k-core 与 LPA：无向投影）"
    ) % total


def find_absolute_paths(text):
    matches = []
    for pattern in ABS_PATH_PATTERNS:
        matches.extend(match.group(0) for match in pattern.finditer(text))
    return sorted(set(matches))


def scope_from_token(value):
    """从数据集名、tag 或目录键中识别 full / 1% / 10% 口径。"""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if not text:
        return None
    if re.search(r"(?<![a-z0-9])e10(?![a-z0-9])", text):
        return "10%"
    if re.search(r"(?<![a-z0-9])e1(?![a-z0-9])", text):
        return "1%"
    if text in {"full", "facebook", "livejournal"}:
        return "full"
    return None


def scope_from_fraction(value):
    """把 0.01/0.1/1.0 这类比例规范成 1%/10%/full 等可读标识。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0 or number > 1:
        return None
    if abs(number - 1.0) < 1e-12:
        return "full"
    percent = number * 100
    if abs(percent - round(percent)) < 1e-9:
        return "%d%%" % int(round(percent))
    return "%g%%" % round(percent, 6)


def filename_scope_markers(filename):
    marker = scope_from_token(filename)
    if marker:
        return {marker}
    lowered = filename.lower()
    if lowered.startswith(("facebook_", "livejournal_")):
        return {"full"}
    return set()


def json_scope_markers(payload, filename):
    """递归收集 JSON 内的 dataset/tag/scope/sample_frac/比例口径。"""
    markers = set()

    def visit(node, parent_key=None):
        if parent_key:
            marker = scope_from_token(parent_key)
            if marker:
                markers.add(marker)
        if isinstance(node, dict):
            scope = node.get("scope")
            if isinstance(scope, str) and scope.strip().lower() == "full":
                markers.add("full")
            if "sample_frac" in node:
                marker = scope_from_fraction(node.get("sample_frac"))
                if marker:
                    markers.add(marker)
            if "frac" in node:
                marker = scope_from_fraction(node.get("frac"))
                if marker:
                    markers.add(marker)
            for key in ("dataset", "tag"):
                marker = scope_from_token(node.get(key))
                if marker:
                    markers.add(marker)
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    visit(value, key)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    visit(item, parent_key)

    visit(payload)
    if not markers:
        markers.update(filename_scope_markers(filename))
    return markers


def csv_scope_markers(path):
    """从 scope/dataset/frac 列或文件名收集 CSV 口径。"""
    markers = set()
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        for row in reader:
            if "scope" in row:
                value = (row.get("scope") or "").strip().lower()
                if value == "full":
                    markers.add("full")
                elif value in {"sample", "10%", "1%"}:
                    token = scope_from_token(value)
                    if token:
                        markers.add(token)
            if "dataset" in row:
                markers.add(scope_from_token(row.get("dataset")))
            if "frac" in row:
                markers.add(scope_from_fraction(row.get("frac")))
    markers.discard(None)
    if not markers:
        markers.update(filename_scope_markers(path.name))
    return markers


def check_scope_metadata():
    checked = 0
    missing = []
    for path in sorted(RESULTS.rglob("*")):
        if not path.is_file() or path.name == "final_acceptance.json":
            continue
        suffix = path.suffix.lower()
        if suffix == ".json":
            markers = json_scope_markers(load_json(path.relative_to(PROJECT_ROOT).as_posix()), path.name)
        elif suffix == ".csv":
            markers = csv_scope_markers(path)
        else:
            continue
        checked += 1
        if not markers:
            missing.append(path.relative_to(PROJECT_ROOT).as_posix())
    if missing:
        return False, "以下结果无法识别全量/1%/10% 口径：%s" % missing
    return True, "扫描 %d 个 JSON/CSV，全部记录或可追溯数据口径" % checked


def check_relative_paths():
    result_files = sorted(
        path for path in RESULTS.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".csv"}
    )
    violations = []
    for path in result_files:
        text = path.read_text(encoding="utf-8-sig")
        found = find_absolute_paths(text)
        if found:
            violations.append({
                "file": path.relative_to(PROJECT_ROOT).as_posix(),
                "paths": found,
            })
    if violations:
        return False, json.dumps(violations, ensure_ascii=False)
    return True, "扫描 %d 个 JSON/CSV，未发现机器绝对路径" % len(result_files)


def dashboard_source_paths(root=None):
    root = PROJECT_ROOT if root is None else Path(root)
    candidates = [
        root / "app.py",
        root / "src" / "dashboard_data.py",
        root / "src" / "dashboard_ui.py",
    ]
    dashboard_sources = [path for path in candidates if path.is_file()]
    pages_dir = root / "src" / "dashboard_pages"
    if pages_dir.is_dir():
        dashboard_sources.extend(
            sorted(
                path
                for path in pages_dir.rglob("*.py")
                if "__pycache__" not in path.parts
            )
        )
    for dirname in ("dashboard", "frontend", "web"):
        directory = root / dirname
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".py", ".js", ".jsx", ".ts", ".tsx", ".vue", ".html", ".json"
            }:
                dashboard_sources.append(path)
    return dashboard_sources


def check_dashboard_references():
    contract_path = "results/dashboard_data_quality_contract.json"
    contract = load_json(contract_path)
    files = contract.get("files") or {}
    if not files:
        return False, "大屏数据质量契约未列出结果文件"

    missing = []
    absolute = []
    for key, relative_path in files.items():
        if Path(relative_path).is_absolute() or find_absolute_paths(relative_path):
            absolute.append("%s=%s" % (key, relative_path))
            continue
        if not (PROJECT_ROOT / relative_path).is_file():
            missing.append("%s=%s" % (key, relative_path))
    if missing or absolute:
        return False, "缺失 %s；绝对路径 %s" % (missing, absolute)

    dashboard_sources = dashboard_source_paths()
    broken = []
    for source in dashboard_sources:
        text = source.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r"results/[A-Za-z0-9_./-]+", text):
            referenced = match.group(0).rstrip(".,;，。")
            if not (PROJECT_ROOT / referenced).exists():
                broken.append({
                    "source": source.relative_to(PROJECT_ROOT).as_posix(),
                    "missing": referenced,
                })
    if broken:
        return False, json.dumps(broken, ensure_ascii=False)
    return True, "契约内 %d 个文件均存在；扫描 %d 个大屏源码文件，断链 0 个" % (
        len(files), len(dashboard_sources)
    )


def main():
    acceptance = Acceptance()
    acceptance.run("1. 当前必交文件", check_required_files)
    acceptance.run("2. JSON 必填字段", check_json_fields)
    acceptance.run("3. Facebook 规模", lambda: check_scale("facebook"))
    acceptance.run("4. LiveJournal 规模", lambda: check_scale("livejournal"))
    acceptance.run("5. Facebook 无向口径", check_facebook_undirected)
    acceptance.run("6. Top10 双实现一致", check_topn_consistency)
    acceptance.run("7. 度数方向字段", check_degree_contracts)
    acceptance.run("8. 组件规模求和", check_component_sums)
    acceptance.run("9. 结果 JSON 图类型", check_graph_types)
    acceptance.run("10. 结果口径标记", check_scope_metadata)
    acceptance.run("11. 无绝对路径", check_relative_paths)
    acceptance.run("12. 大屏源码引用", check_dashboard_references)
    acceptance.run("13. 数据集与页面完整性", check_page_completeness)
    acceptance.run("14. Issue #2 度分布", check_issue2_completion)
    acceptance.run("15. Issue #5 PageRank", check_issue5_completion)
    acceptance.run("16. 社区稳定性与覆盖度", check_community_validation)

    facebook = load_json("results/facebook_summary.json")
    livejournal = load_json("results/livejournal_summary.json")
    consistency = load_json("results/topn_consistency.json")
    pagerank = load_json(PAGERANK_SUMMARY_JSON)
    payload = {
        "all_passed": acceptance.all_passed,
        "passed": sum(item["status"] == "PASS" for item in acceptance.checks),
        "failed": sum(item["status"] == "FAIL" for item in acceptance.checks),
        "checks": acceptance.checks,
        "key_numbers": {
            "facebook": {
                "nodes": facebook["nodes"],
                "edges": facebook["edges"],
                "graph_type": facebook["graph_type"],
                "max_degree": load_json("results/facebook_degree_summary.json")["max_degree"],
            },
            "livejournal": {
                "nodes": livejournal["nodes"],
                "edges": livejournal["edges"],
                "graph_type": load_json(
                    "results/livejournal_warehouse_summary.json"
                )["graph_type"],
            },
            "topn": {
                "same_nodes": consistency["same_nodes"],
                "same_degrees": consistency["same_degrees"],
                "same_ranked_pairs": consistency["same_ranked_pairs"],
            },
            "pagerank": {
                "workload": pagerank["workload"],
                "effective_parallelism": pagerank["machine"][
                    "local_star_effective_parallelism"
                ],
                "full_median_seconds": pagerank["scale"][-1]["median_seconds"],
                "best_shuffle_partitions": pagerank[
                    "best_shuffle_partitions"
                ],
                "saturation_observed": pagerank["scale_growth"][
                    "saturation_observed"
                ],
            },
        },
        "unresolved": [
            item["name"] for item in acceptance.checks
            if item["status"] == "FAIL"
        ],
    }
    output = RESULTS / "final_acceptance.json"
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(
        "\n结论：%d/%d PASS%s"
        % (
            payload["passed"],
            len(acceptance.checks),
            "" if acceptance.all_passed else "，存在未解决错误",
        )
    )
    print("验收文件：results/final_acceptance.json")
    return 0 if acceptance.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
