# -*- coding: utf-8 -*-
"""社交网络结构分析数字大屏公共入口。

D 只维护入口、导航、公共样式和页面注册；具体页面的网络关系与指标由各自模块负责。
"""
from __future__ import annotations

import streamlit as st

from src import dashboard_ui as ui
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

    st.title("社交网络结构分析数字大屏")
    st.caption("Facebook / LiveJournal · 页面模块化展示 · 数据来源 results/")

    st.sidebar.header("大屏控制")
    dataset = st.sidebar.selectbox(
        "数据集",
        options=list(ui.DATASET_NAMES),
        format_func=lambda value: ui.DATASET_NAMES[value],
        key="dataset",
    )
    formal_mode = st.sidebar.checkbox(
        "正式展示模式（隐藏未接入页面与暂无结果模块）",
        value=True,
        help="开启后只显示已接入页面并隐藏空模块；关闭后显示未接入说明、缺失占位和来源文件。",
        key="formal_mode",
    )
    ui.set_formal_mode(formal_mode)

    registrations = load_page_registrations()
    ready_count = sum(item.ready for item in registrations)
    pending_count = sum(item.pending for item in registrations)
    st.sidebar.metric("已接入页面", f"{ready_count} / {len(registrations)}")
    if pending_count:
        st.sidebar.caption(f"待接入模块：{pending_count} 个（A/B/C 合并后自动出现）")
    st.sidebar.caption("页面只读取正式结果或图视图，不使用模拟数据。")

    pages = _visible_pages(registrations, formal_mode)
    if not pages:
        st.warning("当前没有可显示的页面模块。")
        return

    tabs = st.tabs([item.spec.title for item in pages])
    for tab, item in zip(tabs, pages):
        with tab:
            if item.ready:
                try:
                    item.render(dataset)
                except Exception as exc:  # 页面失败不应导致整个大屏白屏
                    ui.render_page_error(item.spec.module, exc)
            elif item.pending:
                ui.pending_page_state(
                    item.spec.title,
                    item.spec.owner,
                    item.spec.module,
                )
            else:
                ui.render_page_error(
                    item.spec.module,
                    item.error or "未知模块错误",
                )


main()
