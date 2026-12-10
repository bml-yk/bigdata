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
        "results/facebook_warehouse_summary.json": "undirected",
    },
    "livejournal": {
        "results/livejournal_components_summary.json": "directed",
        "results/livejournal_warehouse_summary.json": "directed",
    },
}


class Acceptance:
    def __init__(self):
        self.checks = []

    def run(self, name, function):
        try:
            passed, detail = function()
        except Exception as exc:  # 检查器自身异常也必须转换成可读的 FAIL
            passed, detail = False, "%s: %s" % (type(exc).__name__, exc)
        status = "PASS" if passed else "FAIL"
        print("%-4s %-28s %s" % (status, name, detail))
        self.checks.append({
            "name": name,
            "status": status,
            "passed": bool(passed),
            "detail": detail,
        })
        return passed

    @property
    def all_passed(self):
        return bool(self.checks) and all(item["passed"] for item in self.checks)


def load_json(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError("缺少 %s" % relative_path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError("缺少 %s" % relative_path)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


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
    return True, "%d 个结果 JSON 的图类型正确（Facebook 无向 / LiveJournal 有向）" % total


def find_absolute_paths(text):
    matches = []
    for pattern in ABS_PATH_PATTERNS:
        matches.extend(match.group(0) for match in pattern.finditer(text))
    return sorted(set(matches))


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

    dashboard_sources = []
    for dirname in ("dashboard", "frontend", "web"):
        root = PROJECT_ROOT / dirname
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".py", ".js", ".jsx", ".ts", ".tsx", ".vue", ".html", ".json"
            }:
                dashboard_sources.append(path)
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
    return True, "契约内 %d 个文件均存在；大屏源码断链 0 个" % len(files)


def main():
    acceptance = Acceptance()
    acceptance.run("1. Facebook 规模", lambda: check_scale("facebook"))
    acceptance.run("2. LiveJournal 规模", lambda: check_scale("livejournal"))
    acceptance.run("3. Facebook 无向口径", check_facebook_undirected)
    acceptance.run("4. Top10 双实现一致", check_topn_consistency)
    acceptance.run("5. 结果 JSON 图类型", check_graph_types)
    acceptance.run("6. 无绝对路径", check_relative_paths)
    acceptance.run("7. 大屏引用文件存在", check_dashboard_references)

    facebook = load_json("results/facebook_summary.json")
    livejournal = load_json("results/livejournal_summary.json")
    consistency = load_json("results/topn_consistency.json")
    payload = {
        "all_passed": acceptance.all_passed,
        "passed": sum(item["passed"] for item in acceptance.checks),
        "failed": sum(not item["passed"] for item in acceptance.checks),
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
            item["name"] for item in acceptance.checks if not item["passed"]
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
