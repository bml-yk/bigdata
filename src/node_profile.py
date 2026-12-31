# -*- coding: utf-8 -*-
"""Pure node-profile logic for the existing "节点与影响力" page.

This module deliberately has no Streamlit, filesystem, network, or Spark
dependency. It only combines one public graph view with an optional,
scope-checked node-profile overlay and returns fields with provenance.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter


STATUS_AVAILABLE = "available"
STATUS_MISSING = "missing"
STATUS_SCOPE_MISMATCH = "scope_mismatch"
STATUS_INVALID = "invalid"
VALID_STATUSES = {
    STATUS_AVAILABLE,
    STATUS_MISSING,
    STATUS_SCOPE_MISMATCH,
    STATUS_INVALID,
}

BOWTIE_LABELS = {
    "in": "IN 上游",
    "core": "SCC 强连通核心",
    "out": "OUT 下游",
    "tubes": "Tubes 管状区域",
    "tendrils": "Tendrils 触须区域",
    "disconnected": "Disconnected 断开区域",
}

_MISSING = object()


def _field(status, *, value=None, scope=None, source=None, reason=None):
    if status not in VALID_STATUSES:
        raise ValueError(f"未知字段状态：{status}")
    return {
        "status": status,
        "value": value,
        "scope": scope,
        "source": source,
        "reason": reason,
    }


def _finite_number(value, *, non_negative=False):
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if non_negative and number < 0:
        return None
    return number


def _non_negative_integer(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        integer = int(value)
        return integer if integer >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _source_id(node):
    value = node.get("source_id")
    if value is None or str(value).strip() == "":
        value = node.get("id", "")
    return str(value)


def _internal_id(node):
    return str(node.get("id", ""))


def _view_nodes(view):
    return [
        node for node in (view.get("nodes") or [])
        if isinstance(node, dict) and node.get("id") is not None
    ]


def _view_edges(view):
    return [
        edge for edge in (view.get("edges") or [])
        if isinstance(edge, dict)
        and edge.get("source") is not None
        and edge.get("target") is not None
    ]


def view_scope_label(dataset, view):
    scope = view.get("scope") or {}
    tag = scope.get("tag")
    scope_kind = scope.get("scope")
    sample_frac = _finite_number(scope.get("sample_frac"))
    if dataset == "livejournal":
        if tag == "livejournal_e1" or (
            scope_kind == "sample"
            and sample_frac is not None
            and math.isclose(sample_frac, 0.01, abs_tol=1e-12)
        ):
            return "LiveJournal 1% 边抽样（当前图视图）"
        return "LiveJournal 当前图视图"
    if dataset == "facebook":
        ego = _non_negative_integer(scope.get("ego"))
        if ego is not None:
            return f"Facebook 无向图（ego {ego}，当前图视图）"
        return "Facebook 无向图（当前图视图）"
    return "当前图视图"


def view_nodes_sha256(view):
    """Hash stable source IDs in sorted UTF-8 order for overlay scope checks."""
    stable_ids = sorted(_source_id(node) for node in _view_nodes(view))
    payload = "\n".join(stable_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def find_node(view, source_id):
    """Find by source_id first, then fall back to the internal graph-view id."""
    wanted = str(source_id)
    nodes = _view_nodes(view)
    matches = [node for node in nodes if _source_id(node) == wanted]
    if not matches:
        matches = [node for node in nodes if _internal_id(node) == wanted]
    if not matches:
        return None
    return sorted(matches, key=lambda node: (_internal_id(node), _source_id(node)))[0]


def _node_pagerank(node):
    attributes = node.get("attributes") or {}
    if "pagerank" not in attributes or attributes.get("pagerank") is None:
        return _MISSING, None
    value = attributes.get("pagerank")
    number = _finite_number(value, non_negative=True)
    return (number, None) if number is not None else (None, value)


def rank_pagerank(view):
    """Rank finite, non-negative person PageRank values within one graph view."""
    eligible = []
    for node in _view_nodes(view):
        if node.get("kind") != "person":
            continue
        score, _invalid = _node_pagerank(node)
        if score is _MISSING or score is None:
            continue
        eligible.append((node, float(score)))
    eligible.sort(key=lambda pair: (-pair[1], _source_id(pair[0]), _internal_id(pair[0])))
    total = len(eligible)
    rank_map = {}
    for rank, (node, score) in enumerate(eligible, 1):
        not_higher = sum(1 for _other, value in eligible if value <= score)
        rank_map[_internal_id(node)] = {
            "source_id": _source_id(node),
            "score": score,
            "rank": rank,
            "eligible_nodes": total,
            "percentile": not_higher / total if total else None,
        }
    return rank_map


def validate_node_profile_overlay(dataset, view, overlay):
    """Validate the complete overlay before any node field is trusted."""
    if overlay is None:
        return {
            "status": STATUS_MISSING,
            "reason": "未找到节点档案补全文件",
            "nodes": {},
            "overlay": None,
        }
    if not isinstance(overlay, dict):
        return {
            "status": STATUS_INVALID,
            "reason": "补全文件顶层不是 JSON 对象",
            "nodes": {},
            "overlay": overlay,
        }
    if overlay.get("_load_error"):
        return {
            "status": STATUS_INVALID,
            "reason": str(overlay["_load_error"]),
            "nodes": {},
            "overlay": overlay,
        }
    scope = view.get("scope") or {}
    if overlay.get("module") != "node_profile_overlay":
        return {
            "status": STATUS_INVALID,
            "reason": "module 必须为 node_profile_overlay",
            "nodes": {},
            "overlay": overlay,
        }
    if overlay.get("schema_version") != "1.0":
        return {
            "status": STATUS_INVALID,
            "reason": "schema_version 必须为 1.0",
            "nodes": {},
            "overlay": overlay,
        }
    expected = {
        "dataset": dataset,
        "tag": scope.get("tag"),
        "view_id": view.get("view_id"),
    }
    mismatched = [
        key for key, value in expected.items()
        if overlay.get(key) != value
    ]
    if mismatched:
        return {
            "status": STATUS_SCOPE_MISMATCH,
            "reason": "补全文件范围不一致：" + "、".join(mismatched),
            "nodes": {},
            "overlay": overlay,
        }
    if overlay.get("view_nodes_sha256") != view_nodes_sha256(view):
        return {
            "status": STATUS_INVALID,
            "reason": "补全文件 view_nodes_sha256 与当前图视图不一致",
            "nodes": {},
            "overlay": overlay,
        }
    nodes = overlay.get("nodes")
    if not isinstance(nodes, dict):
        return {
            "status": STATUS_INVALID,
            "reason": "补全文件 nodes 必须是按 source_id 索引的对象",
            "nodes": {},
            "overlay": overlay,
        }
    allowed = {_source_id(node) for node in _view_nodes(view)}
    extra = sorted(set(str(key) for key in nodes) - allowed)
    if extra:
        return {
            "status": STATUS_INVALID,
            "reason": f"补全文件含当前视图外节点：{extra[:5]}",
            "nodes": {},
            "overlay": overlay,
        }
    return {
        "status": STATUS_AVAILABLE,
        "reason": None,
        "nodes": {str(key): value for key, value in nodes.items()},
        "overlay": overlay,
    }


def _overlay_node(overlay_info, source_id):
    if overlay_info["status"] != STATUS_AVAILABLE:
        return {}
    value = overlay_info["nodes"].get(str(source_id))
    return value if isinstance(value, dict) else {}


def _overlay_failure(overlay_info, source):
    return _field(
        overlay_info["status"],
        source=source,
        reason=overlay_info["reason"],
    )


def _overlay_value(entry, key):
    if not isinstance(entry, dict) or key not in entry:
        return _MISSING
    field = entry.get(key)
    if not isinstance(field, dict) or "value" not in field:
        return None
    return field


def _connection_field(dataset, view, node):
    scope = view_scope_label(dataset, view)
    if view.get("directed"):
        attributes = node.get("attributes") or {}
        in_value = _non_negative_integer(attributes.get("in_degree"))
        out_value = _non_negative_integer(attributes.get("out_degree"))
        if in_value is None or out_value is None:
            return _field(
                STATUS_MISSING if attributes.get("in_degree") is None
                or attributes.get("out_degree") is None else STATUS_INVALID,
                scope=scope,
                source="当前图视图 attributes.in_degree / attributes.out_degree",
                reason="有向视图必须同时提供非负整数入度和出度",
            )
        sample_raw = attributes.get("sample_degree")
        sample_degree = _non_negative_integer(sample_raw)
        if sample_raw is not None and sample_degree is None:
            return _field(
                STATUS_INVALID,
                scope=scope,
                source="当前图视图 attributes.sample_degree",
                reason="sample_degree 必须是非负整数",
            )
        return _field(
            STATUS_AVAILABLE,
            value={
                "mode": "directed",
                "in_degree": in_value,
                "out_degree": out_value,
                "sample_degree": sample_degree,
            },
            scope=scope,
            source="当前图视图 attributes.in_degree / attributes.out_degree",
        )
    raw = node.get("degree", _MISSING)
    degree = _non_negative_integer(raw)
    if raw is _MISSING or raw is None:
        return _field(
            STATUS_MISSING,
            scope=scope,
            source="当前图视图 degree",
            reason="当前图视图没有无向度",
        )
    if degree is None:
        return _field(
            STATUS_INVALID,
            scope=scope,
            source="当前图视图 degree",
            reason="degree 必须是非负整数",
        )
    return _field(
        STATUS_AVAILABLE,
        value={"mode": "undirected", "degree": degree},
        scope=scope,
        source="当前图视图 degree",
    )


def _pagerank_field(dataset, view, node, ranks):
    scope = view_scope_label(dataset, view)
    score, invalid = _node_pagerank(node)
    if score is _MISSING:
        return _field(
            STATUS_MISSING,
            scope=scope,
            source="当前图视图 attributes.pagerank",
            reason="当前图视图没有节点 PageRank",
        )
    if score is None:
        return _field(
            STATUS_INVALID,
            scope=scope,
            source="当前图视图 attributes.pagerank",
            reason=f"PageRank 不是有限非负数：{invalid!r}",
        )
    rank = ranks.get(_internal_id(node))
    if rank is None:
        return _field(
            STATUS_INVALID,
            scope=scope,
            source="当前图视图 attributes.pagerank",
            reason="节点未进入当前视图 PageRank 有效排名集合",
        )
    return _field(
        STATUS_AVAILABLE,
        value={
            "score": rank["score"],
            "rank": rank["rank"],
            "eligible_nodes": rank["eligible_nodes"],
            "percentile": rank["percentile"],
        },
        scope=scope + "，排名仅限当前视图",
        source="当前图视图 attributes.pagerank",
    )


def _parse_overlay_numeric_field(field, *, integer=False):
    if field is _MISSING:
        return _MISSING
    if not isinstance(field, dict) or "value" not in field:
        return None
    value = _non_negative_integer(field.get("value")) if integer else _finite_number(
        field.get("value"), non_negative=True
    )
    if value is None:
        return None
    return {
        "value": value,
        "scope": field.get("scope"),
        "source": field.get("source"),
    }


def _core_field(dataset, view, node, overlay_info):
    scope = view_scope_label(dataset, view)
    attributes = node.get("attributes") or {}
    view_raw = attributes.get("core_number", _MISSING)
    view_core = _non_negative_integer(view_raw)
    view_available = view_core is not None
    view_invalid = view_raw is not _MISSING and view_raw is not None and not view_available

    source_id = _source_id(node)
    overlay_raw = _overlay_value(_overlay_node(overlay_info, source_id), "core_number")
    overlay_core = _parse_overlay_numeric_field(overlay_raw, integer=True)
    overlay_available = isinstance(overlay_core, dict)
    overlay_invalid = overlay_core is None

    if view_invalid:
        return _field(
            STATUS_INVALID,
            scope="无向简单投影",
            source="当前图视图 attributes.core_number",
            reason="core_number 必须是非负整数",
        )
    if overlay_invalid:
        return _field(
            STATUS_INVALID,
            scope="无向简单投影",
            source="results/node_profiles/<tag>/<view_id>.json",
            reason="补全文件 core_number 结构或数值非法",
        )
    if view_available and overlay_available:
        if view_core != overlay_core["value"]:
            return _field(
                STATUS_INVALID,
                scope="无向简单投影",
                source=[
                    "当前图视图 attributes.core_number",
                    overlay_core.get("source"),
                ],
                reason=(
                    "图视图 core_number=%s 与补全值 %s 冲突"
                    % (view_core, overlay_core["value"])
                ),
            )
        return _field(
            STATUS_AVAILABLE,
            value=view_core,
            scope="无向简单投影",
            source="当前图视图 attributes.core_number",
        )
    if view_available:
        return _field(
            STATUS_AVAILABLE,
            value=view_core,
            scope="无向简单投影",
            source="当前图视图 attributes.core_number",
        )
    if overlay_available:
        return _field(
            STATUS_AVAILABLE,
            value=overlay_core["value"],
            scope=overlay_core.get("scope") or "无向简单投影",
            source=overlay_core.get("source"),
        )
    if overlay_info["status"] != STATUS_AVAILABLE:
        return _overlay_failure(
            overlay_info,
            "results/node_profiles/<tag>/<view_id>.json",
        )
    return _field(
        STATUS_MISSING,
        scope="无向简单投影",
        source="当前图视图 attributes.core_number 或 results/node_profiles/<tag>/<view_id>.json",
        reason="当前图视图和补全文件均没有节点 core_number",
    )


def _list_membership(raw):
    if isinstance(raw, str):
        return [raw] if raw.strip() else None
    if isinstance(raw, list):
        values = [str(item) for item in raw if isinstance(item, (str, int)) and str(item).strip()]
        return sorted(set(values)) if len(values) == len(raw) else None
    return None


def _scalar_membership(raw):
    if isinstance(raw, str) and raw.strip():
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return str(raw)
    return None


def _membership_from_overlay(overlay_node, key):
    memberships = overlay_node.get("memberships")
    if not isinstance(memberships, dict) or key not in memberships:
        return _MISSING
    item = memberships.get(key)
    if not isinstance(item, dict) or "value" not in item:
        return None
    return item


def _membership_field(dataset, view, node, overlay_info, key, *, overlapping=False):
    scope = view_scope_label(dataset, view)
    view_value = (node.get("memberships") or {}).get(key, _MISSING)
    overlay_node = _overlay_node(overlay_info, _source_id(node))
    overlay_item = _membership_from_overlay(overlay_node, key)

    view_parsed = _MISSING
    if view_value is not _MISSING:
        view_parsed = (
            _list_membership(view_value) if overlapping
            else _scalar_membership(view_value)
        )
    overlay_parsed = _MISSING
    if overlay_item is not _MISSING:
        raw = overlay_item.get("value") if isinstance(overlay_item, dict) else None
        overlay_parsed = (
            _list_membership(raw) if overlapping
            else _scalar_membership(raw)
        )

    if view_value is not _MISSING and view_parsed is None:
        return _field(
            STATUS_INVALID,
            scope=scope,
            source=f"当前图视图 memberships.{key}",
            reason="成员数组结构非法",
        )
    if overlay_item is not _MISSING and overlay_parsed is None:
        return _field(
            STATUS_INVALID,
            scope=scope,
            source=f"results/node_profiles/<tag>/<view_id>.json memberships.{key}",
            reason="补全 membership 结构非法",
        )
    if view_parsed is not _MISSING and overlay_parsed is not _MISSING:
        if view_parsed != overlay_parsed:
            return _field(
                STATUS_INVALID,
                scope=scope,
                source=[
                    f"当前图视图 memberships.{key}",
                    overlay_item.get("source") if isinstance(overlay_item, dict) else None,
                ],
                reason="图视图与补全 membership 冲突",
            )
        return _field(
            STATUS_AVAILABLE,
            value=view_parsed,
            scope=scope,
            source=f"当前图视图 memberships.{key}",
        )
    if view_parsed is not _MISSING:
        return _field(
            STATUS_AVAILABLE,
            value=view_parsed,
            scope=scope,
            source=f"当前图视图 memberships.{key}",
        )
    if overlay_parsed is not _MISSING:
        item_tag = overlay_item.get("tag") if isinstance(overlay_item, dict) else None
        expected_tag = (view.get("scope") or {}).get("tag")
        if item_tag not in (None, expected_tag):
            return _field(
                STATUS_SCOPE_MISMATCH,
                scope=scope,
                source=f"results/node_profiles/<tag>/<view_id>.json memberships.{key}",
                reason=f"membership tag={item_tag} 与视图 tag={expected_tag} 不一致",
            )
        return _field(
            STATUS_AVAILABLE,
            value=overlay_parsed,
            scope=scope,
            source=f"results/node_profiles/<tag>/<view_id>.json memberships.{key}",
        )
    if overlay_info["status"] not in (STATUS_AVAILABLE, STATUS_MISSING):
        return _overlay_failure(
            overlay_info,
            f"results/node_profiles/<tag>/<view_id>.json memberships.{key}",
        )
    return _field(
        STATUS_MISSING,
        scope=scope,
        source=f"当前图视图 memberships.{key} 或 results/node_profiles/<tag>/<view_id>.json",
        reason=f"当前视图和补全文件均没有 {key} 归属",
    )


def _primary_partition(dataset, view, node, overlay_info):
    if dataset == "facebook":
        ego = _non_negative_integer((view.get("scope") or {}).get("ego"))
        key = "louvain_ego" if ego is not None else "louvain"
        field = _membership_field(dataset, view, node, overlay_info, key)
        return key, field
    tag = (view.get("scope") or {}).get("tag")
    if dataset == "livejournal" and tag == "livejournal_e1":
        return "lpa", _membership_field(
            dataset, view, node, overlay_info, "lpa"
        )
    if dataset == "livejournal":
        return "lpa", _field(
            STATUS_SCOPE_MISMATCH,
            scope=view_scope_label(dataset, view),
            source="LiveJournal LPA 补全",
            reason="LPA 补全只允许用于 livejournal_e1",
        )
    return "community", _field(
        STATUS_MISSING,
        scope=view_scope_label(dataset, view),
        reason="没有该数据集的互斥社区口径",
    )


def _bowtie_field(dataset, view, node, overlay_info):
    tag = (view.get("scope") or {}).get("tag")
    scope = view_scope_label(dataset, view)
    if dataset != "livejournal" or tag != "livejournal_e1":
        return _field(
            STATUS_SCOPE_MISMATCH,
            scope=scope,
            source="data/parquet/_derived/livejournal_e1/ads/bowtie_assignments",
            reason="领结区域只允许用于 LiveJournal 1% 边抽样",
        )
    raw = _overlay_value(
        _overlay_node(overlay_info, _source_id(node)),
        "bowtie_region",
    )
    if raw is _MISSING:
        if overlay_info["status"] != STATUS_AVAILABLE:
            return _overlay_failure(
                overlay_info,
                "data/parquet/_derived/livejournal_e1/ads/bowtie_assignments",
            )
        return _field(
            STATUS_MISSING,
            scope=scope,
            source="data/parquet/_derived/livejournal_e1/ads/bowtie_assignments",
            reason="补全文件没有该节点的领结区域",
        )
    if not isinstance(raw, dict) or str(raw.get("value", "")).lower() not in BOWTIE_LABELS:
        return _field(
            STATUS_INVALID,
            scope=scope,
            source="results/node_profiles/livejournal_e1/<view_id>.json bowtie_region",
            reason="领结区域值不在公开枚举中",
        )
    value = str(raw["value"]).lower()
    item_tag = raw.get("tag")
    if item_tag not in (None, "livejournal_e1"):
        return _field(
            STATUS_SCOPE_MISMATCH,
            scope=scope,
            source=raw.get("source"),
            reason=f"领结区域 tag={item_tag} 不是 livejournal_e1",
        )
    return _field(
        STATUS_AVAILABLE,
        value={
            "region": value,
            "label": raw.get("label") or BOWTIE_LABELS[value],
        },
        scope=scope,
        source=raw.get("source")
        or "data/parquet/_derived/livejournal_e1/ads/bowtie_assignments",
    )


def _adjacency(view):
    nodes = {_internal_id(node) for node in _view_nodes(view)}
    out_edges = {node: set() for node in nodes}
    in_edges = {node: set() for node in nodes}
    undirected = {node: set() for node in nodes}
    for edge in _view_edges(view):
        source = str(edge["source"])
        target = str(edge["target"])
        if source == target or source not in nodes or target not in nodes:
            continue
        if view.get("directed"):
            out_edges[source].add(target)
            in_edges[target].add(source)
        else:
            undirected[source].add(target)
            undirected[target].add(source)
    return {
        "out": out_edges,
        "in": in_edges,
        "undirected": undirected,
    }


def _neighbor_counts(dataset, view, selected_id, adjacency, overlay_info):
    node_by_id = {_internal_id(node): node for node in _view_nodes(view)}
    selected = node_by_id.get(str(selected_id))
    if selected is None:
        return STATUS_INVALID, {"reason": "所选节点不在当前视图"}
    _algorithm, selected_community = _primary_partition(
        dataset, view, selected, overlay_info
    )
    if selected_community["status"] != STATUS_AVAILABLE:
        return selected_community["status"], {
            "reason": selected_community["reason"],
            "source": selected_community["source"],
        }
    selected_value = selected_community["value"]

    def summarize(neighbor_ids):
        labels = []
        for neighbor_id in sorted(neighbor_ids):
            neighbor = node_by_id[neighbor_id]
            _algo, community = _primary_partition(
                dataset, view, neighbor, overlay_info
            )
            labels.append(
                community["value"]
                if community["status"] == STATUS_AVAILABLE
                else None
            )
        total = len(labels)
        labeled = [value for value in labels if value is not None]
        same = sum(value == selected_value for value in labeled)
        cross = len(labeled) - same
        distribution = Counter(labeled)
        return {
            "total_neighbors": total,
            "labeled_neighbors": len(labeled),
            "unlabeled_neighbors": total - len(labeled),
            "same_community": same,
            "cross_community": cross,
            "cross_ratio": cross / len(labeled) if labeled else None,
            "coverage": len(labeled) / total if total else None,
            "neighbor_communities": [
                {"community_id": key, "neighbor_count": count}
                for key, count in sorted(
                    distribution.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ],
        }

    if view.get("directed"):
        return STATUS_AVAILABLE, {
            "mode": "directed",
            "community_algorithm": _algorithm,
            "selected_community": selected_value,
            "out": summarize(adjacency["out"].get(str(selected_id), set())),
            "in": summarize(adjacency["in"].get(str(selected_id), set())),
        }
    return STATUS_AVAILABLE, {
        "mode": "undirected",
        "community_algorithm": _algorithm,
        "selected_community": selected_value,
        **summarize(adjacency["undirected"].get(str(selected_id), set())),
    }


def _relation_set(view, source_id):
    """Return directional neighbor-relation tokens using stable source IDs."""
    nodes = {_internal_id(node): node for node in _view_nodes(view)}
    selected = find_node(view, source_id)
    if selected is None:
        return set()
    selected_id = _internal_id(selected)
    adjacency = _adjacency(view)
    relations = set()
    if view.get("directed"):
        for neighbor_id in adjacency["out"].get(selected_id, set()):
            neighbor = nodes.get(neighbor_id)
            if neighbor is not None:
                relations.add(("out", _source_id(neighbor)))
        for neighbor_id in adjacency["in"].get(selected_id, set()):
            neighbor = nodes.get(neighbor_id)
            if neighbor is not None:
                relations.add(("in", _source_id(neighbor)))
    else:
        for neighbor_id in adjacency["undirected"].get(selected_id, set()):
            neighbor = nodes.get(neighbor_id)
            if neighbor is not None:
                relations.add(("undirected", _source_id(neighbor)))
    return relations


def build_connection_similarity(view, source_id, limit=5):
    """Compute explainable directional/undirected neighbor Jaccard similarity."""
    if limit < 0:
        raise ValueError("limit 不能为负数")
    selected = find_node(view, source_id)
    scope = "当前图视图内"
    source = "当前图视图 edges"
    if selected is None:
        return _field(
            STATUS_INVALID,
            value=[],
            scope=scope,
            source=source,
            reason="所选节点不在当前图视图",
        )
    selected_relations = _relation_set(view, _source_id(selected))
    if not selected_relations:
        return _field(
            STATUS_MISSING,
            value=[],
            scope=scope,
            source=source,
            reason="所选节点没有可比较的邻居",
        )
    rows = []
    for candidate in _view_nodes(view):
        if candidate.get("kind") != "person" or _internal_id(candidate) == _internal_id(selected):
            continue
        relations = _relation_set(view, _source_id(candidate))
        if not relations:
            continue
        union = selected_relations | relations
        if not union:
            continue
        common = selected_relations & relations
        rows.append({
            "id": _internal_id(candidate),
            "source_id": _source_id(candidate),
            "label": str(candidate.get("label", _source_id(candidate))),
            "similarity": len(common) / len(union),
            "common_relations": len(common),
            "union_relations": len(union),
        })
    rows.sort(
        key=lambda item: (
            -item["similarity"],
            -item["common_relations"],
            item["source_id"],
        )
    )
    rows = rows[:limit]
    if not rows:
        return _field(
            STATUS_MISSING,
            value=[],
            scope=scope,
            source=source,
            reason="当前视图没有其他具有连接模式的节点",
        )
    return _field(
        STATUS_AVAILABLE,
        value=rows,
        scope=scope,
        source=source,
    )


def build_node_profile(dataset, view, source_id, overlay=None):
    """Build one complete single-node profile with explicit field statuses."""
    node = find_node(view, source_id)
    if node is None:
        return {
            "status": STATUS_INVALID,
            "reason": "节点不在当前图视图中",
            "dataset": dataset,
            "view_id": view.get("view_id"),
            "node": None,
            "fields": {},
        }
    overlay_info = validate_node_profile_overlay(dataset, view, overlay)
    ranks = rank_pagerank(view)
    adjacency = _adjacency(view)
    community_status, community_value = _neighbor_counts(
        dataset, view, _internal_id(node), adjacency, overlay_info
    )
    community_field = _field(
        community_status,
        value=community_value if community_status == STATUS_AVAILABLE else None,
        scope=view_scope_label(dataset, view),
        source="当前图视图 edges 与范围一致的互斥社区归属",
        reason=community_value.get("reason") if isinstance(community_value, dict) else None,
    )

    memberships = {
        "circle": _membership_field(
            dataset, view, node, overlay_info, "circle", overlapping=True
        ),
        "louvain": _membership_field(
            dataset, view, node, overlay_info, "louvain"
        ),
        "louvain_ego": _membership_field(
            dataset, view, node, overlay_info, "louvain_ego"
        ),
        "lpa": _membership_field(
            dataset, view, node, overlay_info, "lpa"
        ),
    }
    has_source_id = (
        node.get("source_id") is not None
        and str(node.get("source_id")).strip() != ""
    )
    profile = {
        "status": STATUS_AVAILABLE,
        "reason": None,
        "dataset": dataset,
        "view_id": view.get("view_id"),
        "scope": view.get("scope") or {},
        "scope_label": view_scope_label(dataset, view),
        "node": {
            "id": _internal_id(node),
            "source_id": _source_id(node),
            "label": str(node.get("label", _source_id(node))),
            "source_id_fallback": not has_source_id,
        },
        "overlay": {
            "status": overlay_info["status"],
            "reason": overlay_info["reason"],
            "source": (
                "results/node_profiles/%s/%s.json"
                % ((view.get("scope") or {}).get("tag"), view.get("view_id"))
            ),
        },
        "fields": {
            "connection": _connection_field(dataset, view, node),
            "pagerank": _pagerank_field(dataset, view, node, ranks),
            "core_number": _core_field(dataset, view, node, overlay_info),
            "memberships": memberships,
            "community_connections": community_field,
            "bowtie_region": _bowtie_field(dataset, view, node, overlay_info),
        },
        "connection_similarity": build_connection_similarity(
            view, _source_id(node)
        ),
    }
    return profile


def _connection_values(profile):
    field = profile["fields"]["connection"]
    return field["value"] if field["status"] == STATUS_AVAILABLE else None


def _community_comparison(first_profile, second_profile):
    first_connections = first_profile["fields"]["community_connections"]
    second_connections = second_profile["fields"]["community_connections"]
    if first_connections["status"] != STATUS_AVAILABLE or second_connections[
        "status"
    ] != STATUS_AVAILABLE:
        reasons = [
            field.get("reason")
            for field in (first_connections, second_connections)
            if field["status"] != STATUS_AVAILABLE and field.get("reason")
        ]
        return _field(
            STATUS_MISSING,
            scope="当前图视图",
            source="范围一致的互斥社区归属",
            reason=(
                "；".join(reasons)
                if reasons
                else "至少一方没有可用的互斥社区连接字段"
            ),
        )
    first_value = first_connections["value"]
    second_value = second_connections["value"]
    if first_value["community_algorithm"] != second_value["community_algorithm"]:
        return _field(
            STATUS_INVALID,
            scope="当前图视图",
            source="当前图视图与社区补全",
            reason="双方社区算法不同，不能直接比较",
        )
    same = first_value["selected_community"] == second_value["selected_community"]
    return _field(
        STATUS_AVAILABLE,
        value={
            "algorithm": first_value["community_algorithm"],
            "same": same,
            "first_community": first_value["selected_community"],
            "second_community": second_value["selected_community"],
        },
        scope="当前图视图",
        source="范围一致的互斥社区归属",
    )


def _circle_comparison(first_profile, second_profile):
    first = first_profile["fields"]["memberships"]["circle"]
    second = second_profile["fields"]["memberships"]["circle"]
    if first["status"] != STATUS_AVAILABLE or second["status"] != STATUS_AVAILABLE:
        return _field(
            STATUS_MISSING,
            scope="当前图视图",
            source="当前图视图 memberships.circle",
            reason="至少一方没有人工圈子归属",
        )
    shared = sorted(set(first["value"]) & set(second["value"]))
    return _field(
        STATUS_AVAILABLE,
        value={
            "shared_circles": shared,
            "same_any_circle": bool(shared),
            "note": "人工圈子允许重叠，不把共享一个圈子解释为唯一社区相同。",
        },
        scope="当前图视图",
        source="当前图视图 memberships.circle",
    )


def _bowtie_comparison(first_profile, second_profile):
    first = first_profile["fields"]["bowtie_region"]
    second = second_profile["fields"]["bowtie_region"]
    if first["status"] != STATUS_AVAILABLE or second["status"] != STATUS_AVAILABLE:
        return _field(
            STATUS_MISSING,
            scope="LiveJournal 1% 边抽样",
            source="results/node_profiles/livejournal_e1/<view_id>.json",
            reason="至少一方没有范围一致的领结区域",
        )
    return _field(
        STATUS_AVAILABLE,
        value={
            "same": first["value"]["region"] == second["value"]["region"],
            "first_region": first["value"],
            "second_region": second["value"],
        },
        scope="LiveJournal 1% 边抽样",
        source="领结区域补全",
    )


def compare_nodes(dataset, view, first_id, second_id, overlay=None):
    """Compare two nodes only inside the same graph view."""
    first_node = find_node(view, first_id)
    second_node = find_node(view, second_id)
    if first_node is None or second_node is None:
        return {
            "status": STATUS_INVALID,
            "reason": "至少一个节点不在当前图视图，不能比较",
            "value": None,
        }
    if _internal_id(first_node) == _internal_id(second_node):
        return {
            "status": STATUS_INVALID,
            "reason": "请选择两个不同节点",
            "value": None,
        }
    first_profile = build_node_profile(
        dataset, view, _source_id(first_node), overlay
    )
    second_profile = build_node_profile(
        dataset, view, _source_id(second_node), overlay
    )
    first_relations = _relation_set(view, _source_id(first_node))
    second_relations = _relation_set(view, _source_id(second_node))
    union = first_relations | second_relations
    common_relations = first_relations & second_relations
    similarity = len(common_relations) / len(union) if union else None

    adjacency = _adjacency(view)
    def neighbor_sources(mapping, key):
        node_by_id = {_internal_id(node): node for node in _view_nodes(view)}
        return {
            _source_id(node_by_id[neighbor_id])
            for neighbor_id in mapping.get(key, set())
            if neighbor_id in node_by_id
        }

    if view.get("directed"):
        first_out = neighbor_sources(adjacency["out"], _internal_id(first_node))
        second_out = neighbor_sources(adjacency["out"], _internal_id(second_node))
        first_in = neighbor_sources(adjacency["in"], _internal_id(first_node))
        second_in = neighbor_sources(adjacency["in"], _internal_id(second_node))
        common_neighbors = {
            "mode": "directed",
            "out": {
                "common": sorted(first_out & second_out),
                "first_only": sorted(first_out - second_out),
                "second_only": sorted(second_out - first_out),
                "common_count": len(first_out & second_out),
                "first_only_count": len(first_out - second_out),
                "second_only_count": len(second_out - first_out),
            },
            "in": {
                "common": sorted(first_in & second_in),
                "first_only": sorted(first_in - second_in),
                "second_only": sorted(second_in - first_in),
                "common_count": len(first_in & second_in),
                "first_only_count": len(first_in - second_in),
                "second_only_count": len(second_in - first_in),
            },
        }
    else:
        first_neighbors = neighbor_sources(
            adjacency["undirected"], _internal_id(first_node)
        )
        second_neighbors = neighbor_sources(
            adjacency["undirected"], _internal_id(second_node)
        )
        common_neighbors = {
            "mode": "undirected",
            "common": sorted(first_neighbors & second_neighbors),
            "first_only": sorted(first_neighbors - second_neighbors),
            "second_only": sorted(second_neighbors - first_neighbors),
            "common_count": len(first_neighbors & second_neighbors),
            "first_only_count": len(first_neighbors - second_neighbors),
            "second_only_count": len(second_neighbors - first_neighbors),
        }

    first_connection = _connection_values(first_profile)
    second_connection = _connection_values(second_profile)
    differences = _field(
        STATUS_AVAILABLE
        if first_connection is not None and second_connection is not None
        else STATUS_MISSING,
        value=(
            {
                "connection": (
                    first_connection,
                    second_connection,
                ),
                "pagerank_score_difference": (
                    first_profile["fields"]["pagerank"]["value"]["score"]
                    - second_profile["fields"]["pagerank"]["value"]["score"]
                    if first_profile["fields"]["pagerank"]["status"] == STATUS_AVAILABLE
                    and second_profile["fields"]["pagerank"]["status"] == STATUS_AVAILABLE
                    else None
                ),
            }
            if first_connection is not None and second_connection is not None
            else None
        ),
        scope=view_scope_label(dataset, view),
        source="当前图视图",
        reason=(
            None
            if first_connection is not None and second_connection is not None
            else "至少一方基础连接字段不可用"
        ),
    )
    return {
        "status": STATUS_AVAILABLE,
        "reason": None,
        "first": first_profile,
        "second": second_profile,
        "common_neighbors": common_neighbors,
        "connection_similarity": {
            "similarity": similarity,
            "common_relations": len(common_relations),
            "union_relations": len(union),
        },
        "community_comparison": _community_comparison(
            first_profile, second_profile
        ),
        "circle_comparison": _circle_comparison(
            first_profile, second_profile
        ),
        "bowtie_comparison": _bowtie_comparison(
            first_profile, second_profile
        ),
        "field_differences": differences,
    }
