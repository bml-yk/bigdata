# -*- coding: utf-8 -*-
"""从仓库 Parquet 分析层读取模块 7 的真实基线和固定社区归属。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class BaselineData:
    dataset: str
    tag: str
    graph_type: str
    edges: list[tuple[int, int]]
    community_by_node: dict[int, str]
    community_available: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        nodes = set()
        for src, dst in self.edges:
            nodes.add(src)
            nodes.add(dst)
        return len(nodes)


def _parquet_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix == ".parquet"
        and not path.name.startswith(".")
    )


def _read_edges(tag: str, root: Path) -> tuple[list[tuple[int, int]], int, dict[str, Any]]:
    import pyarrow.parquet as pq

    edge_dir = root / "data" / "parquet" / tag / "edges"
    files = _parquet_files(edge_dir)
    if not files:
        raise FileNotFoundError(f"找不到输入边表：{edge_dir}")
    import pyarrow as pa

    tables = [pq.read_table(path, columns=["src", "dst"]) for path in files]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    raw_rows = table.num_rows
    pairs = []
    duplicate_edges = 0
    self_loops = 0
    seen: set[tuple[int, int]] = set()
    src_values = table.column("src").to_pylist()
    dst_values = table.column("dst").to_pylist()
    for raw_src, raw_dst in zip(src_values, dst_values):
        src, dst = int(raw_src), int(raw_dst)
        if src == dst:
            self_loops += 1
            continue
        key = (src, dst)
        if key in seen:
            duplicate_edges += 1
            continue
        seen.add(key)
        pairs.append(key)
    pairs.sort()
    info = {
        "input_edge_dir": f"data/parquet/{tag}/edges",
        "input_parquet_files": len(files),
        "raw_rows_read": raw_rows,
        "clean_edges": len(pairs),
        "duplicate_edges_removed": duplicate_edges,
        "self_loops_removed": self_loops,
        "min_src_or_dst": min(min(src, dst) for src, dst in pairs) if pairs else None,
        "max_src_or_dst": max(max(src, dst) for src, dst in pairs) if pairs else None,
    }
    return pairs, raw_rows, info


def _read_community(
    tag: str,
    algorithm: str,
    keep_nodes: set[int],
    root: Path,
) -> tuple[dict[int, str], bool, dict[str, Any]]:
    import pyarrow.parquet as pq

    community_dir = (
        root
        / "data"
        / "parquet"
        / tag
        / "ads"
        / "community_assignments"
        / f"algorithm={algorithm}"
    )
    files = _parquet_files(community_dir)
    info = {
        "community_input": (
            f"data/parquet/{tag}/ads/community_assignments/algorithm={algorithm}"
            if files
            else None
        ),
        "community_algorithm": algorithm,
        "community_rows_matched": 0,
        "community_nodes_unassigned": len(keep_nodes),
    }
    if not files:
        return {}, False, info

    labels: dict[int, str] = {}
    for path in files:
        table = pq.read_table(path, columns=["node_id", "group_id"])
        for raw_node, raw_group in zip(
            table.column("node_id").to_pylist(),
            table.column("group_id").to_pylist(),
        ):
            node = int(raw_node)
            if node in keep_nodes:
                labels[node] = str(raw_group)
    info["community_rows_matched"] = len(labels)
    info["community_nodes_unassigned"] = len(keep_nodes) - len(labels)
    return labels, True, info


def load_baseline(
    tag: str = "livejournal_e1",
    max_src: int | None = 20000,
    community_algorithm: str | None = "lpa",
    root: Path | str = ROOT,
    load_community: bool = True,
) -> BaselineData:
    """读取真实有向边和固定社区归属；max_src 为确定性过滤阈值。"""
    root = Path(root)
    edges, raw_rows, edge_info = _read_edges(tag, root)
    raw_rows_before_filter = raw_rows
    selection_rule = None
    subset_ratio = 1.0
    if max_src is not None:
        if not isinstance(max_src, int) or isinstance(max_src, bool) or max_src < 1:
            raise ValueError("max_src 必须是正整数")
        before = len(edges)
        edges = [(src, dst) for src, dst in edges if src < max_src]
        subset_ratio = (len(edges) / before) if before else 0.0
        selection_rule = f"src < {max_src}"
        edge_info = dict(edge_info)
        # 过滤前先清洗得到的是 tag 内全部唯一边数；这里同时记录过滤前规模。
        edge_info["tag_clean_edges_before_filter"] = before
        edge_info["filtered_clean_edges"] = len(edges)
        edge_info["filter_rule"] = selection_rule
        edge_info["duplicate_edges_removed"] = edge_info.get("duplicate_edges_removed", 0)
        edge_info["self_loops_removed"] = edge_info.get("self_loops_removed", 0)
        edge_info["raw_rows_read"] = raw_rows_before_filter

    if not edges:
        raise ValueError("过滤后的基线边为空")

    nodes = set()
    for src, dst in edges:
        nodes.add(src)
        nodes.add(dst)

    summary_path = root / "results" / f"{tag}_summary.json"
    summary = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            summary = {}
    source_edges_total = summary.get("edges") if isinstance(summary, dict) else None
    if not isinstance(source_edges_total, int) or source_edges_total < 1:
        source_edges_total = edge_info.get("tag_clean_edges_before_filter", len(edges))

    if load_community and community_algorithm:
        community, available, community_info = _read_community(
            tag, community_algorithm, nodes, root
        )
    else:
        community, available, community_info = {}, False, {
            "community_input": None,
            "community_algorithm": None,
            "community_rows_matched": 0,
            "community_nodes_unassigned": len(nodes),
        }

    source_sample_frac = summary.get("sample_frac")
    if source_sample_frac is None:
        source_sample_frac = 1.0 if tag == "facebook" else None
    source_sample_mode = summary.get("sample_mode")
    metadata = {
        "dataset": "livejournal" if tag.startswith("livejournal") else tag,
        "tag": tag,
        "graph_type": summary.get("graph_type") or "directed",
        "graph_scope": "sample" if tag != "facebook" or max_src is not None else "full",
        "source_edges": source_edges_total,
        "sample_frac": source_sample_frac,
        "sample_mode": source_sample_mode,
        "experiment_subset": {
            "mode": "deterministic_src_prefix_filter" if max_src is not None else "none",
            "rule": selection_rule,
            "ratio_of_tag_clean_edges": round(subset_ratio, 8),
            "random_seed": None,
        },
        "edges": edge_info,
        "community": community_info,
        "input_files": [
            edge_info["input_edge_dir"],
            *(
                [community_info["community_input"]]
                if community_info.get("community_input")
                else []
            ),
        ],
        "note": (
            "livejournal_e1 是 LiveJournal 的 1% 边抽样；本实验在其上按 src 阈值"
            "确定性截取受控实例子图，非随机抽样，不能外推为 LiveJournal 全量结论。"
            if tag.startswith("livejournal")
            else "基线来自仓库清理后的 Parquet 边表。"
        ),
    }
    return BaselineData(
        dataset="livejournal" if tag.startswith("livejournal") else tag,
        tag=tag,
        graph_type=summary.get("graph_type") or "directed",
        edges=edges,
        community_by_node=community,
        community_available=available,
        metadata=metadata,
    )
