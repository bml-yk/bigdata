"""数字大屏统一读取 results/ 中由分析脚本生成的结果。

大屏页面只调用本模块的函数，不直接拼业务数字。
所有路径均相对仓库根目录，缺失文件时返回 None 或空 DataFrame，
由页面按“正式展示模式”决定隐藏模块或显示“暂无结果”。
"""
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
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_csv(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ):
        return pd.DataFrame()


def _read_first_csv(filenames):
    for filename in filenames:
        if (RESULTS_DIR / filename).is_file():
            return _read_csv(filename)
    return pd.DataFrame()


def _source(filename):
    return f"results/{filename}"


def _updated_at(filename):
    path = RESULTS_DIR / filename
    if not path.is_file():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def scope_text(scope=None, sample_frac=None, sample_mode=None):
    """把结果文件中的 scope/sample_frac 转成统一口径标签。"""
    if scope == "full" or sample_frac == 1.0:
        return "全量"
    if sample_frac is not None:
        percent = f"{float(sample_frac):.0%}"
        if sample_mode == "edge":
            return f"{percent} 边抽样"
        if sample_mode == "physical_shards":
            return f"{percent} 物理分片抽样"
        return f"{percent} 抽样"
    if scope == "sample":
        return "抽样（比例未标注）"
    if scope:
        return str(scope)
    return "口径未标注"


def frac_range_text(frame, frac_column="frac", physical_shards=False):
    """根据抽样比例列生成“1% 边抽样 + 全量”之类的范围说明。"""
    if frame is None or frame.empty or frac_column not in frame:
        return "口径未标注"
    fracs = sorted({float(value) for value in frame[frac_column].dropna()})
    if not fracs:
        return "口径未标注"
    sampled = [value for value in fracs if value < 1.0]
    parts = []
    if sampled:
        unit = "物理分片抽样" if physical_shards else "边抽样"
        if len(sampled) == 1:
            parts.append(f"{sampled[0]:.0%} {unit}")
        else:
            parts.append(
                f"{sampled[0]:.0%}–{sampled[-1]:.0%} {unit}"
            )
    if any(value >= 1.0 for value in fracs):
        parts.append("100% 全量")
    return " + ".join(parts) if parts else "全量"


def load_overview(dataset):
    """读取数据仓库汇总、原始 summary 与规模校验状态。"""
    warehouse_name = f"{dataset}_warehouse_summary.json"
    warehouse = _read_json(warehouse_name)
    if warehouse is None:
        return None

    base_name = f"{dataset}_summary.json"
    base = _read_json(base_name) or {}

    expected = warehouse.get("expected") or {}
    checked = [key for key in ("nodes", "edges") if key in expected]
    if checked:
        matched = all(expected[key] == warehouse.get(key) for key in checked)
        status = "数据规模与预期一致" if matched else "数据规模与预期不一致"
    else:
        status = "结果已生成（无预期规模可校验）"

    sources = [_source(warehouse_name)]
    if (RESULTS_DIR / base_name).is_file():
        sources.append(_source(base_name))
    return {
        "warehouse": warehouse,
        "base": base,
        "status": status,
        "sources": sources,
        "updated_at": _updated_at(warehouse_name),
    }


def load_degree_summary(dataset):
    filename = f"{dataset}_degree_summary.json"
    return {"summary": _read_json(filename), "source": _source(filename)}


def load_degree_distribution(dataset):
    """Facebook 读单一无向分布；LiveJournal 合并入度/出度两个 CSV。"""
    if dataset == "livejournal":
        in_name = "livejournal_degree_dist_in.csv"
        out_name = "livejournal_degree_dist_out.csv"
        frames = []
        sources = []
        for filename in (in_name, out_name):
            if (RESULTS_DIR / filename).is_file():
                frames.append(_read_csv(filename))
                sources.append(_source(filename))
        if frames:
            frame = pd.concat(frames, ignore_index=True)
            return {"frame": frame, "sources": sources}
        return {
            "frame": pd.DataFrame(),
            "sources": [_source(in_name), _source(out_name)],
        }

    filename = f"{dataset}_degree_dist.csv"
    return {
        "frame": _read_csv(filename),
        "sources": [_source(filename)],
    }


def load_top20(dataset):
    return _read_first_csv(
        [f"{dataset}_top20.csv", f"{dataset}_warehouse_top20.csv"]
    )


def load_components(dataset):
    """读取连通性结果；LiveJournal 另带 1% 边抽样的强连通/k-core 结果。"""
    primary_name = f"{dataset}_components_summary.json"
    primary = _read_json(primary_name)
    e1 = None
    if dataset == "livejournal":
        e1_name = "livejournal_e1_components_summary.json"
        e1 = _read_json(e1_name)
    if primary is None and e1 is None:
        return None

    result = {
        "primary": primary,
        "primary_source": _source(primary_name),
    }

    kcore_sizes_name = f"{dataset}_kcore_sizes.csv"
    result["kcore_sizes"] = _read_csv(kcore_sizes_name)
    result["kcore_sizes_source"] = _source(kcore_sizes_name)
    kcore_summary_name = f"{dataset}_kcore_summary.json"
    result["kcore_summary"] = _read_json(kcore_summary_name)
    result["kcore_summary_source"] = _source(kcore_summary_name)

    if dataset == "livejournal":
        result["e1"] = e1
        result["e1_source"] = _source(e1_name)
        e1_kcore_sizes_name = "livejournal_e1_kcore_sizes.csv"
        result["e1_kcore_sizes"] = _read_csv(e1_kcore_sizes_name)
        result["e1_kcore_sizes_source"] = _source(e1_kcore_sizes_name)
        e1_kcore_summary_name = "livejournal_e1_kcore_summary.json"
        result["e1_kcore_summary"] = _read_json(e1_kcore_summary_name)
        result["e1_kcore_summary_source"] = _source(e1_kcore_summary_name)

    return result


def load_community_results(dataset):
    """读取社区检测结果，区分 Facebook 全量与 LiveJournal 1% LPA。"""
    if dataset == "facebook":
        circles_name = "facebook_circles_summary.json"
        nmi_name = "facebook_circles_nmi.csv"
        community_name = "facebook_community_summary.json"
        stability_name = "facebook_louvain_stability.csv"
        pairwise_name = "facebook_stability_pairwise_nmi.csv"
        return {
            "circles": _read_json(circles_name),
            "circles_details": _read_csv(nmi_name),
            "community": _read_json(community_name),
            "stability": _read_csv(stability_name),
            "pairwise": _read_csv(pairwise_name),
            "sources": [
                _source(circles_name),
                _source(nmi_name),
                _source(community_name),
                _source(stability_name),
                _source(pairwise_name),
            ],
        }

    summary_name = "livejournal_e1_lpa_summary.json"
    diagnostics_name = "livejournal_e1_lpa_diagnostics.json"
    stability_name = "livejournal_e1_lpa_stability.csv"
    pairwise_name = "livejournal_e1_lpa_pairwise_nmi.csv"
    return {
        "summary": _read_json(summary_name),
        "diagnostics": _read_json(diagnostics_name),
        "details": _read_csv(stability_name),
        "pairwise": _read_csv(pairwise_name),
        "sources": [
            _source(summary_name),
            _source(diagnostics_name),
            _source(stability_name),
            _source(pairwise_name),
        ],
    }


def load_scale_results(dataset):
    filename = f"{dataset}_scale_localall.csv"
    return _read_csv(filename), _source(filename)


def load_pagerank_results():
    """LiveJournal PageRank 性能实验汇总（Issue #5）。"""
    summary_name = "livejournal_pagerank_scale_summary.json"
    summary = _read_json(summary_name)
    sources = [_source(summary_name)]
    for filename in (
        "livejournal_pagerank_scale_local1.csv",
        "livejournal_pagerank_scale_local4.csv",
        "livejournal_pagerank_scale_localall.csv",
        "livejournal_pagerank_parallel.csv",
        "livejournal_pagerank_shuffle.csv",
    ):
        if (RESULTS_DIR / filename).is_file():
            sources.append(_source(filename))
    return {"summary": summary, "sources": sources}


def load_network_module_summary(module, tag):
    """读取模块 1—7 的统一结果；缺失、损坏或接口错误时返回 None。"""
    try:
        from src.network_lab.framework import load_module_summary

        payload = load_module_summary(module=module, tag=tag, root=RESULTS_DIR)
    except (ImportError, OSError, TypeError, ValueError):
        payload = None
    return {
        "summary": payload,
        "source": f"results/{module}/{tag}_summary.json",
    }


def load_bowtie_results(dataset):
    if dataset != "livejournal":
        return {
            "summary": None,
            "source": "results/bowtie/livejournal_e1_summary.json",
        }
    return load_network_module_summary("bowtie", "livejournal_e1")


def load_quality_status():
    """读取全项目最终质量门禁，页面不得自行拼造通过状态。"""
    filename = "final_acceptance.json"
    return {"payload": _read_json(filename), "source": _source(filename)}
