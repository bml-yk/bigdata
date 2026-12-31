# -*- coding: utf-8 -*-
"""Reusable Streamlit panel for node profiles and same-view comparison."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import dashboard_ui as ui
from src import node_profile as profiles


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def _read_overlay_file(path: Path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        return {"_load_error": f"补全文件不可读：{type(exc).__name__}"}

    def reject_constant(value):
        raise ValueError(f"JSON 不允许 {value}")

    try:
        payload = json.loads(text, parse_constant=reject_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"_load_error": f"补全文件损坏：{exc}"}
    if not isinstance(payload, dict):
        return {"_load_error": "补全文件顶层不是 JSON 对象"}
    return payload


def load_node_profile_overlay(results_root, dataset, view):
    """Load only the overlay belonging to the current tag and view_id."""
    tag = str((view.get("scope") or {}).get("tag", ""))
    view_id = str(view.get("view_id", ""))
    if (
        not tag
        or not view_id
        or "/" in tag
        or "\\" in tag
        or ".." in Path(tag).parts
        or "/" in view_id
        or "\\" in view_id
        or ".." in Path(view_id).parts
    ):
        return {"_load_error": "图视图 tag 或 view_id 含非法路径字符"}
    base = (Path(results_root) / "node_profiles" / tag).resolve()
    path = (base / f"{view_id}.json").resolve()
    try:
        path.relative_to(base)
    except ValueError:
        return {"_load_error": "补全文件路径越界"}
    return _read_overlay_file(path)


def _field_text(field):
    if field["status"] != profiles.STATUS_AVAILABLE:
        return ui.MISSING_TEXT
    value = field["value"]
    return value


def _connection_text(value):
    if value["mode"] == "undirected":
        return f"无向度 {ui.format_integer(value['degree'])}"
    text = (
        f"入度 {ui.format_integer(value['in_degree'])}｜"
        f"出度 {ui.format_integer(value['out_degree'])}"
    )
    if value.get("sample_degree") is not None:
        text += f"｜抽样关系度 {ui.format_integer(value['sample_degree'])}"
    return text


def _pagerank_text(value):
    percentile = value.get("percentile")
    percentile_text = (
        ui.MISSING_TEXT
        if percentile is None
        else f"{float(percentile):.2%}"
    )
    return (
        f"{float(value['score']):.8f}｜当前视图第 "
        f"{ui.format_integer(value['rank'])} / "
        f"{ui.format_integer(value['eligible_nodes'])}｜"
        f"百分位 {percentile_text}"
    )


def _community_connection_rows(value):
    rows = []
    if value["mode"] == "directed":
        for direction, label in (("out", "出边"), ("in", "入边")):
            item = value[direction]
            rows.append({
                "方向": label,
                "邻居数": item["total_neighbors"],
                "已标注社区": item["labeled_neighbors"],
                "未标注社区": item["unlabeled_neighbors"],
                "社区内": item["same_community"],
                "跨社区": item["cross_community"],
                "跨社区比例": item["cross_ratio"],
                "覆盖率": item["coverage"],
            })
    else:
        rows.append({
            "方向": "无向",
            "邻居数": value["total_neighbors"],
            "已标注社区": value["labeled_neighbors"],
            "未标注社区": value["unlabeled_neighbors"],
            "社区内": value["same_community"],
            "跨社区": value["cross_community"],
            "跨社区比例": value["cross_ratio"],
            "覆盖率": value["coverage"],
        })
    return rows


def _neighbor_distribution_rows(value):
    sections = (
        [("出边", value["out"]), ("入边", value["in"])]
        if value["mode"] == "directed"
        else [("无向", value)]
    )
    rows = []
    for label, item in sections:
        for community in item["neighbor_communities"]:
            rows.append({
                "方向": label,
                "社区": community["community_id"],
                "邻居数": community["neighbor_count"],
            })
    return rows


def _field_row(label, field, formatter=None):
    available = field["status"] == profiles.STATUS_AVAILABLE
    if available:
        value = formatter(field["value"]) if formatter else field["value"]
        display = value if isinstance(value, str) else str(value)
    else:
        display = ui.MISSING_TEXT
    source = field.get("source")
    if isinstance(source, (list, tuple)):
        source = "；".join(str(item) for item in source if item)
    row = {
        "字段": label,
        "值": display,
        "状态": field["status"],
        "统计范围": field.get("scope") or "",
        "来源": source or "",
    }
    if not available and field.get("reason"):
        row["说明"] = field["reason"]
    return row


def _membership_text(value):
    if isinstance(value, list):
        return "、".join(value)
    return str(value)


def _render_single_profile(profile):
    fields = profile["fields"]
    rows = [
        _field_row(
            "基础连接",
            fields["connection"],
            _connection_text,
        ),
        _field_row(
            "PageRank（当前视图）",
            fields["pagerank"],
            _pagerank_text,
        ),
        _field_row("k-core（无向投影）", fields["core_number"]),
        _field_row(
            "领结区域",
            fields["bowtie_region"],
            lambda value: value["label"],
        ),
    ]
    membership_rows = []
    for key, label in (
        ("circle", "人工圈子（可重叠）"),
        ("louvain_ego", "ego Louvain（互斥）"),
        ("louvain", "全图 Louvain（互斥）"),
        ("lpa", "LPA（互斥）"),
    ):
        field = fields["memberships"].get(key)
        if field is None:
            continue
        membership_rows.append(
            _field_row(label, field, _membership_text)
        )
    combined_rows = rows + membership_rows
    if ui.is_formal_mode():
        combined_rows = [
            row for row in combined_rows
            if row["状态"] == profiles.STATUS_AVAILABLE
        ]
    if combined_rows:
        st.dataframe(
            pd.DataFrame(combined_rows),
            hide_index=True,
            width="stretch",
        )

    community = fields["community_connections"]
    if community["status"] == profiles.STATUS_AVAILABLE:
        value = community["value"]
        st.markdown("**社区连接与邻居社区分布**")
        community_frame = pd.DataFrame(_community_connection_rows(value))
        st.dataframe(
            community_frame,
            hide_index=True,
            width="stretch",
            column_config={
                "跨社区比例": st.column_config.ProgressColumn(
                    "跨社区比例", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "覆盖率": st.column_config.ProgressColumn(
                    "覆盖率", min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )
        distribution = _neighbor_distribution_rows(value)
        if distribution:
            st.dataframe(
                pd.DataFrame(distribution),
                hide_index=True,
                width="stretch",
            )
    elif not ui.is_formal_mode():
        st.caption(
            "社区连接暂无结果："
            + (community.get("reason") or "缺少范围一致的互斥社区归属")
        )

    similarity = profile["connection_similarity"]
    if similarity["status"] == profiles.STATUS_AVAILABLE:
        st.markdown("**连接模式相近节点（邻居 Jaccard）**")
        similarity_frame = pd.DataFrame([
            {
                "节点": item["label"],
                "source_id": item["source_id"],
                "相似度": item["similarity"],
                "共同关系数": item["common_relations"],
                "并集关系数": item["union_relations"],
            }
            for item in similarity["value"]
        ])
        st.dataframe(
            similarity_frame,
            hide_index=True,
            width="stretch",
            column_config={
                "相似度": st.column_config.NumberColumn(
                    "相似度", format="%.4f"
                )
            },
        )
    elif not ui.is_formal_mode():
        st.caption(
            "连接模式相似度暂无结果："
            + (similarity.get("reason") or "没有可比较节点")
        )


def _comparison_rows(comparison):
    first_fields = comparison["first"]["fields"]
    second_fields = comparison["second"]["fields"]
    specs = (
        ("基础连接", "connection", _connection_text),
        ("PageRank", "pagerank", _pagerank_text),
        (
            "k-core（无向投影）",
            "core_number",
            lambda value: ui.format_integer(value),
        ),
        (
            "领结区域",
            "bowtie_region",
            lambda value: value["label"],
        ),
    )
    rows = []
    for label, key, formatter in specs:
        first = first_fields[key]
        second = second_fields[key]
        both_available = (
            first["status"] == profiles.STATUS_AVAILABLE
            and second["status"] == profiles.STATUS_AVAILABLE
        )
        if both_available:
            rows.append({
                "字段": label,
                "节点 A": formatter(first["value"]),
                "节点 B": formatter(second["value"]),
            })
        elif not ui.is_formal_mode():
            reasons = []
            for field in (first, second):
                if field["status"] != profiles.STATUS_AVAILABLE:
                    reason = field.get("reason") or field["status"]
                    if reason not in reasons:
                        reasons.append(reason)
            rows.append({
                "字段": label,
                "节点 A": "不可比较",
                "节点 B": "不可比较",
                "原因": "；".join(reasons),
            })
    return rows


def _comparison_reason(field):
    if field["status"] == profiles.STATUS_AVAILABLE:
        return None
    return field.get("reason") or "缺少范围一致的字段"


def _render_comparison(dataset, view, selected_node, overlay, key_prefix):
    candidates = sorted(
        [
            node for node in view.get("nodes") or []
            if node.get("kind") == "person"
            and str(node.get("id")) != str(selected_node.get("id"))
        ],
        key=lambda node: (
            str(node.get("source_id", node.get("id"))),
            str(node.get("id")),
        ),
    )
    if not candidates:
        st.caption("当前视图没有第二个节点可供比较。")
        return
    labels = {
        str(node["id"]): "%s · %s"
        % (
            node.get("label", node.get("source_id", node["id"])),
            node.get("source_id", node["id"]),
        )
        for node in candidates
    }
    second_id = st.selectbox(
        "选择同一视图中的第二节点",
        options=[str(node["id"]) for node in candidates],
        format_func=lambda node_id: labels[node_id],
        key=(
            f"{key_prefix}_second_{dataset}_"
            f"{(view.get('scope') or {}).get('tag')}_"
            f"{view.get('view_id')}_{selected_node.get('source_id')}"
        ),
    )
    second_node = next(
        node for node in candidates if str(node["id"]) == str(second_id)
    )
    comparison = profiles.compare_nodes(
        dataset,
        view,
        str(selected_node.get("source_id", selected_node["id"])),
        str(second_node.get("source_id", second_node["id"])),
        overlay,
    )
    if comparison["status"] != profiles.STATUS_AVAILABLE:
        if not ui.is_formal_mode():
            st.caption("不可比较：" + str(comparison.get("reason")))
        return
    rows = _comparison_rows(comparison)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    neighbor = comparison["common_neighbors"]
    if neighbor["mode"] == "directed":
        st.markdown(
            "**共同邻居：** 共同出邻居 %s 个，共同入邻居 %s 个；"
            "A 独有出邻居 %s 个、B 独有出邻居 %s 个。"
            % (
                ui.format_integer(neighbor["out"]["common_count"]),
                ui.format_integer(neighbor["in"]["common_count"]),
                ui.format_integer(neighbor["out"]["first_only_count"]),
                ui.format_integer(neighbor["out"]["second_only_count"]),
            )
        )
    else:
        st.markdown(
            "**共同邻居：** %s 个；A 独有 %s 个，B 独有 %s 个。"
            % (
                ui.format_integer(neighbor["common_count"]),
                ui.format_integer(neighbor["first_only_count"]),
                ui.format_integer(neighbor["second_only_count"]),
            )
        )
    similarity = comparison["connection_similarity"]
    if similarity["similarity"] is None:
        if not ui.is_formal_mode():
            st.caption("连接模式相似度：不可比较（至少一方没有邻居关系）。")
    else:
        st.markdown(
            "**连接模式相似度：** %.4f（共同关系 %s / 并集关系 %s）。"
            % (
                similarity["similarity"],
                similarity["common_relations"],
                similarity["union_relations"],
            )
        )

    community = comparison["community_comparison"]
    if community["status"] == profiles.STATUS_AVAILABLE:
        value = community["value"]
        st.caption(
            "互斥社区（%s）：%s；A=%s，B=%s。"
            % (
                value["algorithm"],
                "相同" if value["same"] else "不同",
                value["first_community"],
                value["second_community"],
            )
        )
    else:
        if not ui.is_formal_mode():
            st.caption(
                "互斥社区：不可比较（%s）。" % _comparison_reason(community)
            )

    circles = comparison["circle_comparison"]
    if circles["status"] == profiles.STATUS_AVAILABLE:
        shared = circles["value"]["shared_circles"]
        st.caption(
            "人工圈子：%s。"
            % (
                "共同属于 " + "、".join(shared)
                if shared
                else "没有共同圈子"
            )
        )
    else:
        if not ui.is_formal_mode():
            st.caption(
                "人工圈子：不可比较（%s）。" % _comparison_reason(circles)
            )

    bowtie = comparison["bowtie_comparison"]
    if bowtie["status"] == profiles.STATUS_AVAILABLE:
        value = bowtie["value"]
        st.caption(
            "领结区域：%s；A=%s，B=%s。"
            % (
                "相同" if value["same"] else "不同",
                value["first_region"]["label"],
                value["second_region"]["label"],
            )
        )
    else:
        if not ui.is_formal_mode():
            st.caption(
                "领结区域：不可比较（%s）。" % _comparison_reason(bowtie)
            )


def render_node_profile_panel(
    dataset,
    view,
    selected_node_id,
    overlay=None,
    *,
    key_prefix="node_profile",
):
    """Render the reusable profile panel inside the existing influence page."""
    if overlay is None:
        overlay = load_node_profile_overlay(RESULTS_DIR, dataset, view)
    selected = profiles.find_node(view, selected_node_id)
    if selected is None:
        st.info("所选节点不在当前图视图，无法显示节点档案。")
        return None
    profile = profiles.build_node_profile(
        dataset,
        view,
        str(selected.get("source_id", selected["id"])),
        overlay,
    )
    with st.expander("节点档案与跨模块对比", expanded=False):
        ui.scope_line(profile["scope_label"])
        st.markdown(
            "**当前节点：** %s · source_id `%s`"
            % (profile["node"]["label"], profile["node"]["source_id"])
        )
        if profile["node"].get("source_id_fallback") and not ui.is_formal_mode():
            st.caption("当前节点缺少 source_id，已回退使用图视图内部 id。")
        st.caption(
            "PageRank 排名、邻居、社区连接和相似节点都只针对当前展示图视图；"
            "不能解释为全图排名或全图邻居。"
        )
        overlay_state = profile["overlay"]
        if overlay_state["status"] != profiles.STATUS_AVAILABLE:
            if not ui.is_formal_mode():
                st.info(
                    "跨模块补充字段不可用：%s"
                    % (overlay_state.get("reason") or "补全文件缺失")
                )
                st.caption("预期来源：" + overlay_state["source"])
        _render_single_profile(profile)

        st.markdown("#### 双节点对比（同一图视图）")
        _render_comparison(
            dataset,
            view,
            selected,
            overlay,
            key_prefix,
        )
        sources = [
            f"results/graph_views/{dataset}/manifest.json",
            overlay_state["source"],
        ]
        if overlay_state["status"] == profiles.STATUS_AVAILABLE:
            ui.source_caption(sources)
        else:
            ui.source_caption(
                sources,
                prefix="数据来源与缺失位置",
            )
    return profile
