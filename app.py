# -*- coding: utf-8 -*-
"""社交网络结构分析数字大屏公共入口。

D 只维护入口、导航、公共样式和页面注册；具体页面的网络关系与指标由各自模块负责。
"""
from __future__ import annotations

import streamlit as st

from src import dashboard_ui as ui
from src.dashboard_data import load_quality_status
from src.dashboard_pages import load_page_registrations


def _visible_pages(registrations, formal_mode):
    if formal_mode:
        return [
            item
            for item in registrations
            if item.ready or item.broken
        ]
    return list(registrations)


def main() -> None:
    ui.configure_page()
    ui.apply_global_style()

    ui.render_sidebar_brand()
    dataset = st.sidebar.selectbox(
        "数据集",
        options=list(ui.DATASET_NAMES),
        format_func=lambda value: ui.DATASET_NAMES[value],
        key="dataset",
    )
    formal_mode = st.sidebar.checkbox(
        "正式展示模式",
        value=True,
        help="开启后只显示已接入页面并隐藏空模块；关闭后显示未接入说明、缺失占位和来源文件。",
        key="formal_mode",
    )
    ui.set_formal_mode(formal_mode)

    registrations = load_page_registrations()
    ready_count = sum(item.ready for item in registrations)
    pending_count = sum(item.pending for item in registrations)

    pages = _visible_pages(registrations, formal_mode)
    if not pages:
        st.warning("当前没有可显示的页面模块。")
        return

    page_by_id = {item.spec.id: item for item in pages}
    selected_id = st.session_state.get("analysis_page")
    if selected_id not in page_by_id:
        selected_id = pages[0].spec.id
        st.session_state["analysis_page"] = selected_id
    selected_id = st.sidebar.radio(
        "分析导航",
        options=[item.spec.id for item in pages],
        format_func=lambda value: page_by_id[value].spec.title,
        key="analysis_page",
    )
    selected = page_by_id[selected_id]

    with st.sidebar.container(key="sidebar-status"):
        st.metric("已接入页面", f"{ready_count} / {len(registrations)}")
        status_caption = (
            f"待接入模块 {pending_count} 个 · 页面只读取正式结果"
            if pending_count
            else "仅读取正式结果"
        )
        st.caption(status_caption)

    quality = load_quality_status().get("payload") or {}
    passed = quality.get("passed")
    failed = quality.get("failed")
    quality_total = (
        int(passed) + int(failed)
        if isinstance(passed, (int, float)) and isinstance(failed, (int, float))
        else None
    )
    ui.render_app_header(
        selected.spec.title,
        ui.DATASET_NAMES[dataset],
        formal_mode,
        quality_passed=passed,
        quality_total=quality_total,
        quality_ok=bool(quality.get("all_passed")),
    )

    ui.set_shell_active(True)
    if selected.ready:
        try:
            selected.render(dataset)
        except Exception as exc:  # 页面失败不应导致整个大屏白屏
            ui.render_page_error(selected.spec.module, exc)
    elif selected.pending:
        ui.pending_page_state(
            selected.spec.title,
            selected.spec.owner,
            selected.spec.module,
        )
    else:
        ui.render_page_error(
            selected.spec.module,
            selected.error or "未知模块错误",
        )


main()
