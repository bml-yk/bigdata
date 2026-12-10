"""数字大屏统一读取 results/ 中由分析脚本生成的结果。"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def _read_json(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_csv(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _read_first_csv(filenames):
    for filename in filenames:
        if (RESULTS_DIR / filename).is_file():
            return _read_csv(filename)
    return pd.DataFrame()


def load_overview(dataset):
    """读取数据仓库汇总、文件更新时间与规模校验状态。"""
    filename = f"{dataset}_warehouse_summary.json"
    summary = _read_json(filename)
    if summary is None:
        return None
    expected = summary.get("expected") or {}
    checked = [key for key in ("nodes", "edges") if key in expected]
    if checked:
        matched = all(expected[key] == summary.get(key) for key in checked)
        status = "数据规模与预期一致" if matched else "数据规模与预期不一致"
    else:
        status = "结果已生成（无预期规模可校验）"
    path = RESULTS_DIR / filename
    return {
        "summary": summary,
        "status": status,
        "source": f"results/{filename}",
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    }


def load_degree_summary(dataset):
    filename = f"{dataset}_degree_summary.json"
    return {"summary": _read_json(filename), "source": f"results/{filename}"}


def load_degree_distribution(dataset):
    for filename in (
        f"{dataset}_degree_dist.csv",
        f"{dataset}_degree_dist_out.csv",
    ):
        if (RESULTS_DIR / filename).is_file():
            return {
                "frame": _read_csv(filename),
                "source": f"results/{filename}",
            }
    return {
        "frame": pd.DataFrame(),
        "source": f"results/{dataset}_degree_dist.csv",
    }


def load_top20(dataset):
    return _read_first_csv(
        [f"{dataset}_top20.csv", f"{dataset}_warehouse_top20.csv"]
    )


def load_components_summary(dataset):
    return _read_json(f"{dataset}_components_summary.json")


def load_community_results(dataset):
    if dataset == "facebook":
        return {
            "summary": _read_json("facebook_circles_summary.json"),
            "details": _read_csv("facebook_circles_nmi.csv"),
        }
    return {
        "summary": _read_json("livejournal_e1_lpa_summary.json"),
        "details": _read_csv("livejournal_e1_lpa_stability.csv"),
    }


def load_scale_results(dataset):
    return _read_csv(f"{dataset}_scale_localall.csv")
