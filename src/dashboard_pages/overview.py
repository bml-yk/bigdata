# -*- coding: utf-8 -*-
"""A page: network panorama and structural interpretation."""
from __future__ import annotations

import streamlit as st

from src import dashboard_data as data
from src import dashboard_graph as graph
from src import dashboard_ui as ui


GRAPH_VIEWS_DIR = data.ROOT_DIR / "results" / "graph_views"


def _scope_text(entry: dict) -> str:
    scope = entry.get("scope") or {}
    tag = scope.get("tag", "未标注")
    if scope.get("scope") == "full":
        text = f"全量（{tag}）"
    elif scope.get("sample_frac") is not None:
        unit = "边抽样" if scope.get("sample_mode") == "edge" else "抽样"
        text = f"{scope['sample_frac']:.0%} {unit}（{tag}）"
    else:
        text = f"抽样（{tag}）"
    if scope.get("visual_sample"):
        text += " · 当前图另经视觉裁剪"
    return text


def _global_metrics(dataset: str) -> dict | None:
    result = data.load_overview(dataset)
    return result.get("warehouse") if isinstance(result, dict) else None


def _render_metrics(dataset: str, warehouse: dict) -> None:
    if dataset == "facebook":
        columns = st.columns(5)
        columns[0].metric("节点数", ui.format_integer(warehouse.get("nodes")))
        columns[1].metric("边数", ui.format_integer(warehouse.get("edges")))
        columns[2].metric("图类型", "无向")
        columns[3].metric("最大度", ui.format_integer(warehouse.get("max_degree")))
        columns[4].metric("平均度", ui.format_decimal(warehouse.get("avg_degree")))
    else:
        base_result = data.load_overview(dataset) or {}
        base = base_result.get("base") or {}
        columns = st.columns(5)
        columns[0].metric("节点数", ui.format_integer(warehouse.get("nodes")))
        columns[1].metric("边数", ui.format_integer(warehouse.get("edges")))
        columns[2].metric("图类型", "有向")
        columns[3].metric(
            "最大出度",
            ui.format_integer(base.get("max_out_degree", warehouse.get("max_degree"))),
        )
        columns[4].metric(
            "最大入度",
            ui.format_integer(base.get("max_in_degree", warehouse.get("max_in_degree"))),
        )


def _facebook_findings(warehouse: dict, view: dict | None) -> list[str]:
    nodes = float(warehouse.get("nodes") or 0)
    edges = float(warehouse.get("edges") or 0)
    average = float(warehouse.get("avg_degree") or 0)
    maximum = float(warehouse.get("max_degree") or 0)
    findings = []
    if average > 0:
        findings.append(
            f"最大度是平均度的 {maximum / average:.1f} 倍，关系连接集中在少数枢纽节点。"
        )
    if nodes > 1:
        density = 2 * edges / (nodes * (nodes - 1))
        findings.append(f"全图密度为 {density:.6f}，整体属于稀疏社交网络。")
    components = (data.load_components("facebook") or {}).get("primary") or {}
    weak = components.get("weak") or {}
    if weak.get("biggest_ratio") is not None:
        findings.append(
            f"主连通分量覆盖 {float(weak['biggest_ratio']):.2%} 节点，网络整体连通。"
        )
    if view is not None:
        groupings = view.get("groupings") or []
        if groupings:
            findings.append(
                f"当前视图包含 {len(groupings[0].get('groups') or [])} 个可着色分组，"
                "可切换观察圈子或检测社区的聚集关系。"
            )
    return findings


def _livejournal_findings(warehouse: dict, view: dict | None) -> list[str]:
    result = data.load_overview("livejournal") or {}
    base = result.get("base") or {}
    findings = [
        "LiveJournal 是关注关系构成的有向网络，入度与出度表达不同的信息流角色。"
    ]
    if base.get("max_out_degree") is not None and base.get("max_in_degree") is not None:
        findings.append(
            "全量最大出度为 %s，最大入度为 %s；仅依赖无向度会丢失方向差异。"
            % (
                ui.format_integer(base["max_out_degree"]),
                ui.format_integer(base["max_in_degree"]),
            )
        )
    components = (data.load_components("livejournal") or {}).get("primary") or {}
    weak = components.get("weak") or {}
    if weak.get("biggest_ratio") is not None:
        findings.append(
            f"全量弱连通主分量覆盖 {float(weak['biggest_ratio']):.2%} 节点，"
            "但弱连通不能等同于强连通或双向传播能力。"
        )
    if view is not None:
        findings.append(
            "当前图来自 livejournal_e1 的 1% 边抽样，并进一步裁剪为连通局部视图；"
            "它用于观察结构，不能替代全量指标。"
        )
    return findings


def _render_network(dataset: str, manifest: dict, warehouse: dict) -> None:
    entries = manifest["views"]
    selected_entry = graph.choose_default(manifest)
    if len(entries) > 1:
        entry_by_id = {entry["id"]: entry for entry in entries}
        selected_id = st.selectbox(
            "展示网络",
            options=list(entry_by_id),
            index=list(entry_by_id).index(selected_entry["id"]),
            format_func=lambda item: (
                f"{entry_by_id[item]['title']} · "
                f"{ui.format_integer(entry_by_id[item]['nodes'])} 节点 / "
                f"{ui.format_integer(entry_by_id[item]['edges'])} 边"
            ),
            key=f"overview_view_{dataset}",
        )
        selected_entry = entry_by_id[selected_id]

    view = graph.load_view(GRAPH_VIEWS_DIR, dataset, selected_entry)
    if view is None:
        ui.empty_state(
            f"results/graph_views/{dataset}/{selected_entry.get('path', '')}",
            "图视图文件缺失或不符合契约",
        )
        return

    groupings = view.get("groupings") or []
    grouping_id = groupings[0]["id"] if groupings else None
    if len(groupings) > 1:
        by_id = {item["id"]: item for item in groupings}
        grouping_id = st.selectbox(
            "节点着色",
            options=list(by_id),
            format_func=lambda item: graph.grouping_label(by_id[item]),
            key=f"overview_group_{dataset}_{view['view_id']}",
        )

    left, right = st.columns([1.8, 1], gap="large")
    with left:
        fig = graph.build_network_figure(view, grouping_id=grouping_id)
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(
            f"展示范围：{_scope_text(selected_entry)}｜"
            f"节点 {len(view['nodes']):,} / 边 {len(view['edges']):,}"
        )
        st.caption("选择规则：" + view["scope"]["selection"])
        if view.get("directed"):
            st.caption("连线上的箭头表示原始关系方向；为保持可读性，方向标记最多绘制前 500 条边。")

    with right:
        st.subheader("当前网络解读")
        findings = (
            _facebook_findings(warehouse, view)
            if dataset == "facebook"
            else _livejournal_findings(warehouse, view)
        )
        for finding in findings:
            st.markdown(f"- {finding}")
        focus_nodes = [node for node in view["nodes"] if node.get("is_focus")]
        if focus_nodes:
            focus = focus_nodes[0]
            st.metric("当前焦点节点", focus["label"])
            st.caption(
                f"关系度 {focus['degree']}；"
                f"所属 ego：{view['scope'].get('ego', '—') if dataset == 'facebook' else '不适用'}"
            )
        st.success(
            "结构摘要：网络整体连通，但节点连接并不均匀，少数枢纽对局部结构影响更大。"
            if dataset == "facebook"
            else "结构摘要：当前展示为 1% 抽样中的高连接局部网络，用于观察有向连接形态。"
        )


def render(dataset: str) -> None:
    if dataset not in ui.DATASET_NAMES:
        raise ValueError(f"不支持的数据集：{dataset}")
    warehouse = _global_metrics(dataset)
    if warehouse is None:
        ui.empty_state(f"results/{dataset}_warehouse_summary.json")
        return

    st.subheader("网络全景")
    st.caption(
        "以真实节点和关系为中心；顶部为正式全局指标，下方网络为可浏览的有限展示视图。"
    )
    _render_metrics(dataset, warehouse)
    st.markdown("#### 社交网络结构图")
    manifest = graph.load_manifest(GRAPH_VIEWS_DIR, dataset)
    if manifest is None:
        ui.empty_state(
            f"results/graph_views/{dataset}/manifest.json",
            "尚未生成图视图或 manifest 不符合契约",
        )
        return
    _render_network(dataset, manifest, warehouse)
    ui.source_caption(
        [
            f"results/{dataset}_warehouse_summary.json",
            f"results/graph_views/{dataset}/manifest.json",
        ]
    )
