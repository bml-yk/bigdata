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
]

ISSUE2_FILES = [
    "results/livejournal_degree_summary.json",
    "results/livejournal_degree_dist_in.csv",
    "results/livejournal_degree_dist_out.csv",
    "results/livejournal_top20.csv",
    "figures/livejournal_degree_dist.png",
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
    ]
    dashboard_sources = [path for path in candidates if path.is_file()]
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
    acceptance.run("15. 社区稳定性与覆盖度", check_community_validation)

    facebook = load_json("results/facebook_summary.json")
    livejournal = load_json("results/livejournal_summary.json")
    consistency = load_json("results/topn_consistency.json")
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
