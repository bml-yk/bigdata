# -*- coding: utf-8 -*-
"""故障实验页面数据接口：只读 results/incremental/ 中的正式结果文件。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.streaming import injection_service

ROOT = Path(__file__).resolve().parent.parent.parent
INCREMENTAL_DIR = ROOT / "results" / "incremental"

SOURCE_FILES = (
    "results/incremental/summary.json",
    "results/incremental/reconciliation.json",
    "results/incremental/fault_scenarios.json",
)


def _reject_constant(value: str):
    raise ValueError(f"JSON 不允许 {value}")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def load_page_payload(
    dataset: str = "livejournal",
    results_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """读取模块 7 页面 payload；任一正式文件缺失或损坏时返回 None。"""
    if dataset not in ("livejournal", "livejournal_e1"):
        return None
    base_dir = Path(results_dir) if results_dir is not None else INCREMENTAL_DIR
    summary = _read_json(base_dir / "summary.json")
    reconciliation = _read_json(base_dir / "reconciliation.json")
    fault_scenarios = _read_json(base_dir / "fault_scenarios.json")
    if summary is None or reconciliation is None or fault_scenarios is None:
        return None
    if summary.get("module") != "module_7_incremental_graph":
        return None
    if summary.get("dataset") != "livejournal":
        return None
    if reconciliation.get("module") != "module_7_incremental_graph":
        return None
    if fault_scenarios.get("module") != "module_7_incremental_graph":
        return None
    if summary.get("status") not in ("PASS", "INCOMPLETE", "FAIL"):
        return None
    if not isinstance(reconciliation.get("items"), list):
        return None
    if not isinstance(fault_scenarios.get("fault_groups"), list):
        return None
    return {
        "dataset": dataset,
        "summary": summary,
        "reconciliation": reconciliation,
        "fault_scenarios": fault_scenarios,
        "sources": list(SOURCE_FILES),
        "available": True,
    }


def load_top_degree_rows(
    results_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """读取可选的增量后度数 Top 表；缺失时返回空列表。"""
    base_dir = Path(results_dir) if results_dir is not None else INCREMENTAL_DIR
    path = base_dir / "top_degree_nodes.csv"
    if not path.is_file():
        return []
    import csv

    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            rows = []
            for row in csv.DictReader(handle):
                try:
                    rows.append(
                        {
                            "node_id": int(row["node_id"]),
                            "community_id": row.get("community_id", "unavailable"),
                            "in_degree": int(row["in_degree"]),
                            "out_degree": int(row["out_degree"]),
                            "total_degree": int(row["total_degree"]),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    return []
            return rows
    except OSError:
        return []
