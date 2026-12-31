# -*- coding: utf-8 -*-
"""D 维护的大屏公共样式、格式化和空结果提示。

页面模块只依赖这里的公共组件，不再各自维护一套颜色、格式和错误提示。
"""
from __future__ import annotations

import html
import math
import numbers

import streamlit as st


DATASET_NAMES = {"facebook": "Facebook", "livejournal": "LiveJournal"}
GRAPH_TYPES = {
    "undirected": "无向",
    "directed": "有向",
    "undirected_projection": "无向简单投影",
}
MISSING_TEXT = "暂无结果"

THEME = {
    "sidebar": "#0F2744",
    "sidebar_active": "#1E3A5F",
    "brand": "#2563EB",
    "brand_soft": "#DBEAFE",
    "background": "#F6F8FB",
    "card": "#FFFFFF",
    "border": "#E5EAF1",
    "text": "#0F172A",
    "body": "#334155",
    "muted": "#64748B",
    "grid": "#EEF2F7",
    "success": "#15803D",
    "success_soft": "#DCFCE7",
    "danger": "#B91C1C",
    "danger_soft": "#FEE2E2",
    "radius": "12px",
    "shadow": "0 2px 8px rgba(15,23,42,0.04)",
}

PLOTLY_COLORS = [
    "#2563EB",
    "#0EA5E9",
    "#14B8A6",
    "#6366F1",
    "#F59E0B",
    "#EF4444",
    "#64748B",
]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

_FORMAL_MODE = True


def set_formal_mode(enabled: bool) -> None:
    """设置正式展示模式；False 时显示缺失结果及来源，便于排查。"""
    global _FORMAL_MODE
    _FORMAL_MODE = bool(enabled)


def is_formal_mode() -> bool:
    return _FORMAL_MODE


def configure_page() -> None:
    st.set_page_config(
        page_title="社交网络结构分析数字大屏",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def set_shell_active(enabled: bool = True) -> None:
    """Mark that a page is being rendered inside the application shell."""
    st.session_state["_sn_shell_active"] = bool(enabled)


def page_heading(title: str) -> None:
    """Render a standalone page title, but avoid a duplicate title in the shell."""
    if not st.session_state.get("_sn_shell_active", False):
        st.subheader(title)


def apply_global_style() -> None:
    """All pages share one light workspace + navy sidebar design system."""
    st.markdown(
        """
        <style>
        :root {
            --sn-sidebar: #0F2744;
            --sn-sidebar-active: #1E3A5F;
            --sn-brand: #2563EB;
            --sn-brand-soft: #DBEAFE;
            --sn-bg: #F6F8FB;
            --sn-card: #FFFFFF;
            --sn-border: #E5EAF1;
            --sn-text: #0F172A;
            --sn-body: #334155;
            --sn-muted: #64748B;
            --sn-grid: #EEF2F7;
            --sn-radius: 12px;
            --sn-shadow: 0 2px 8px rgba(15,23,42,0.04);
            --sn-font: "Microsoft YaHei", "PingFang SC", "Noto Sans SC",
                -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        html, body, .stApp, button, input, textarea {
            font-family: var(--sn-font) !important;
        }
        .stApp {
            background: var(--sn-bg) !important;
            color: var(--sn-body);
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: var(--sn-bg) !important;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
        }
        [data-testid="stToolbarActions"],
        [data-testid="stAppDeployButton"],
        [data-testid="stStatusWidget"],
        #MainMenu,
        footer {
            display: none !important;
        }
        [data-testid="stMain"] .block-container {
            max-width: 1500px !important;
            padding: 1.35rem 1.8rem 3rem !important;
            margin: 0 auto !important;
        }
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4 {
            color: var(--sn-text) !important;
            letter-spacing: -0.015em;
        }
        [data-testid="stMain"] .stMarkdown,
        [data-testid="stMain"] p,
        [data-testid="stMain"] li {
            color: var(--sn-body);
        }
        [data-testid="stMain"] [data-testid="stCaptionContainer"] {
            color: var(--sn-muted) !important;
            font-size: 0.82rem;
            line-height: 1.5;
        }
        [data-testid="stTooltipIcon"] {
            color: var(--sn-muted) !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            width: 252px !important;
            min-width: 252px !important;
            max-width: 252px !important;
            background: var(--sn-sidebar) !important;
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        section[data-testid="stSidebar"][data-collapsed="true"] {
            width: 0 !important;
            min-width: 0 !important;
            max-width: 0 !important;
            border-right: 0 !important;
            overflow: hidden !important;
        }
        [data-testid="stSidebarContent"] {
            background: var(--sn-sidebar) !important;
        }
        [data-testid="stSidebarHeader"] {
            height: 46px;
            min-height: 46px;
            padding: 10px 12px 0 18px;
        }
        [data-testid="stSidebarUserContent"] {
            padding: 0.25rem 0.9rem 150px !important;
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.42rem;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
            color: #CBD5E1 !important;
        }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #94A3B8 !important;
            font-size: 0.76rem !important;
            font-weight: 600;
            letter-spacing: 0.04em;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            min-height: 38px !important;
            background: #FFFFFF !important;
            color: var(--sn-text) !important;
            border: 1px solid rgba(255,255,255,0.16) !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] * {
            color: var(--sn-text) !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] svg {
            fill: var(--sn-body) !important;
            color: var(--sn-body) !important;
        }
        [data-testid="stSidebar"] [data-testid="stCheckbox"] label {
            color: #CBD5E1 !important;
            font-size: 0.78rem !important;
            line-height: 1.35 !important;
        }
        [data-testid="stSidebar"] [data-testid="stCheckbox"] svg {
            color: var(--sn-text) !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 2px !important;
            width: 100% !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > div,
        [data-testid="stSidebar"] [data-testid="stRadioOption"] {
            width: 100% !important;
            box-sizing: border-box !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] > div {
            width: 100% !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            min-height: 36px !important;
            padding: 6px 10px !important;
            box-sizing: border-box !important;
            margin: 0 !important;
            border-radius: 8px !important;
            color: #CBD5E1 !important;
            background: transparent !important;
            cursor: pointer !important;
            transition: background 140ms ease, color 140ms ease;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(255,255,255,0.06) !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {
            display: none !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: var(--sn-sidebar-active) !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            box-shadow: inset 3px 0 0 #60A5FA;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label p {
            color: inherit !important;
            font-size: 0.86rem !important;
            line-height: 1.25 !important;
        }
        [data-testid="stSidebarCollapseButton"] {
            display: flex !important;
            visibility: visible !important;
        }
        [data-testid="stSidebarCollapseButton"] button,
        button[data-testid="stExpandSidebarButton"] {
            width: 34px !important;
            height: 34px !important;
            min-height: 34px !important;
            padding: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            border-radius: 9px !important;
            border: 1px solid rgba(255,255,255,0.22) !important;
            background: var(--sn-brand) !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(37,99,235,0.22);
        }
        [data-testid="stSidebarCollapseButton"] button span,
        [data-testid="stSidebarCollapseButton"] button svg,
        button[data-testid="stExpandSidebarButton"] span,
        button[data-testid="stExpandSidebarButton"] svg {
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }
        button[data-testid="stExpandSidebarButton"] {
            position: fixed !important;
            top: 14px !important;
            left: 14px !important;
            z-index: 10000 !important;
            display: inline-flex !important;
        }
        [data-testid="stSidebarResizeHandle"] {
            display: none !important;
        }
        .sn-sidebar-brand {
            padding: 6px 2px 12px;
        }
        .sn-sidebar-brand .sn-sidebar-kicker {
            color: #93C5FD;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            line-height: 1.35;
        }
        .sn-sidebar-brand .sn-sidebar-name {
            color: #FFFFFF;
            font-size: 17px;
            font-weight: 750;
            line-height: 1.3;
            margin-top: 4px;
        }
        .st-key-sidebar-status {
            position: fixed !important;
            left: 34px !important;
            bottom: 16px !important;
            width: 184px !important;
            margin: 0 !important;
            padding: 8px 0 0 !important;
            background: var(--sn-sidebar) !important;
            z-index: 20 !important;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            font-size: 10.5px !important;
            line-height: 1.25 !important;
            color: #94A3B8 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            min-height: 82px !important;
            padding: 12px 14px !important;
            background: rgba(255,255,255,0.06) !important;
            border: 1px solid rgba(255,255,255,0.12) !important;
            border-left: 3px solid #60A5FA !important;
            box-shadow: none !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] p,
        [data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
            font-size: 11px !important;
            line-height: 1.2 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] {
            font-size: 22px !important;
            line-height: 1.2 !important;
        }

        /* App header */
        .sn-app-header {
            min-height: 72px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 20px;
            padding: 13px 18px;
            margin: 0 0 18px;
            background: var(--sn-card);
            border: 1px solid var(--sn-border);
            border-radius: var(--sn-radius);
            box-shadow: var(--sn-shadow);
        }
        .sn-app-header .sn-header-left {
            min-width: 280px;
        }
        .sn-app-header .sn-eyebrow {
            color: var(--sn-muted);
            font-size: 10px;
            font-weight: 750;
            line-height: 1.35;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            overflow: visible;
        }
        .sn-app-header .sn-page-title {
            color: var(--sn-text);
            font-size: 23px;
            font-weight: 760;
            line-height: 1.3;
            margin-top: 3px;
        }
        .sn-header-right {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            flex-wrap: wrap;
            gap: 8px;
        }
        .sn-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            min-height: 28px;
            padding: 4px 10px;
            border-radius: 999px;
            background: #F1F5F9;
            border: 1px solid var(--sn-border);
            color: var(--sn-body);
            font-size: 11px;
            font-weight: 650;
            white-space: nowrap;
        }
        .sn-chip.sn-chip-brand {
            background: var(--sn-brand-soft);
            border-color: #BFDBFE;
            color: #1D4ED8;
        }
        .sn-chip.sn-chip-success {
            background: #DCFCE7;
            border-color: #BBF7D0;
            color: #15803D;
        }
        .sn-chip.sn-chip-danger {
            background: #FEE2E2;
            border-color: #FECACA;
            color: #B91C1C;
        }
        .sn-scope-line {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            max-width: 100%;
            padding: 7px 12px;
            margin: 0 0 10px;
            background: #EFF6FF;
            border: 1px solid #DBEAFE;
            border-radius: 999px;
            color: #1E40AF !important;
            font-size: 12px;
            font-weight: 650;
            line-height: 1.35;
        }
        .sn-scope-line .sn-scope-dot {
            width: 6px;
            height: 6px;
            flex: 0 0 6px;
            border-radius: 50%;
            background: var(--sn-brand);
        }
        .sn-scope-line span:last-child {
            color: #1E40AF !important;
        }
        .sn-scope-line .sn-scope-label {
            color: #64748B !important;
            font-size: 11px;
            font-weight: 650;
            padding-right: 2px;
        }

        /* Cards and Streamlit metrics */
        [data-testid="stMetric"] {
            min-height: 108px;
            height: auto !important;
            background: var(--sn-card) !important;
            border: 1px solid var(--sn-border) !important;
            border-left: 3px solid #93C5FD !important;
            border-radius: var(--sn-radius) !important;
            padding: 16px 18px !important;
            box-shadow: var(--sn-shadow) !important;
            overflow: visible !important;
        }
        [data-testid="stMetricLabel"] p {
            color: var(--sn-muted) !important;
            font-size: 13px !important;
            font-weight: 650 !important;
            line-height: 1.3 !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--sn-text) !important;
            font-size: clamp(23px, 2.15vw, 30px) !important;
            font-weight: 780 !important;
            line-height: 1.18 !important;
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere;
        }
        [data-testid="stMetricDelta"] {
            color: var(--sn-muted) !important;
            font-size: 12px !important;
            line-height: 1.35 !important;
            background: transparent !important;
            padding-left: 0 !important;
        }
        [data-testid="stMetricDelta"] * {
            color: var(--sn-muted) !important;
            background: transparent !important;
        }
        [data-testid="stMetricDelta"] svg,
        [data-testid="stMetricDelta"] [data-testid="stIconMaterial"] {
            display: none !important;
        }
        [data-testid="stExpander"] {
            background: var(--sn-card) !important;
            border: 1px solid var(--sn-border) !important;
            border-radius: var(--sn-radius) !important;
            box-shadow: var(--sn-shadow);
        }
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary {
            background: #FFFFFF !important;
            border-color: var(--sn-border) !important;
            color: var(--sn-body) !important;
        }
        [data-testid="stExpander"] summary {
            border: 0 !important;
            border-radius: var(--sn-radius) !important;
        }
        [data-testid="stExpander"] summary:hover {
            background: #F8FAFC !important;
        }
        [data-testid="stExpander"] summary svg,
        [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
            color: var(--sn-muted) !important;
            fill: var(--sn-muted) !important;
        }
        [data-testid="stAlert"] {
            border-radius: var(--sn-radius) !important;
            border-width: 1px !important;
            background: #F8FAFC !important;
            color: var(--sn-body) !important;
            border-color: var(--sn-border) !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
            background: #F0FDF4 !important;
            border-color: #BBF7D0 !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {
            background: #F0FDF4 !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) * {
            color: #166534 !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
            background: #EFF6FF !important;
            border-color: #BFDBFE !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"] {
            background: #EFF6FF !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) * {
            color: #1E40AF !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
            background: #FFFBEB !important;
            border-color: #FDE68A !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"] {
            background: #FFFBEB !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) * {
            color: #92400E !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
            background: #FEF2F2 !important;
            border-color: #FECACA !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {
            background: #FEF2F2 !important;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) * {
            color: #991B1B !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--sn-border) !important;
            border-radius: var(--sn-radius) !important;
            overflow: hidden;
            background: var(--sn-card) !important;
        }
        [data-testid="stMain"] [data-baseweb="select"] > div {
            background: #FFFFFF !important;
            border: 1px solid var(--sn-border) !important;
            border-radius: 8px !important;
            color: var(--sn-text) !important;
            box-shadow: none !important;
        }
        [data-testid="stMain"] [data-baseweb="select"] * {
            color: var(--sn-text) !important;
        }
        [data-testid="stMain"] [data-baseweb="select"] svg {
            color: var(--sn-body) !important;
            fill: var(--sn-body) !important;
        }
        [data-testid="stPlotlyChart"] {
            background: var(--sn-card);
            border: 1px solid var(--sn-border);
            border-radius: var(--sn-radius);
            box-shadow: var(--sn-shadow);
            padding: 8px 8px 0;
            overflow: hidden !important;
        }
        [data-testid="stPlotlyChart"] > div,
        [data-testid="stPlotlyChart"] .js-plotly-plot {
            overflow: hidden !important;
        }
        .modebar-container {
            top: 7px !important;
            right: 7px !important;
        }
        .modebar {
            background: transparent !important;
            border: 0 !important;
            box-shadow: none !important;
            opacity: 0 !important;
            transition: opacity 140ms ease;
        }
        [data-testid="stPlotlyChart"]:hover .modebar,
        .js-plotly-plot:hover .modebar {
            opacity: 1 !important;
        }
        .modebar-btn path {
            fill: #64748B !important;
        }
        .modebar-btn:hover path {
            fill: #2563EB !important;
        }
        .sn-detail-card {
            background: #FFFFFF;
            border: 1px solid var(--sn-border);
            border-radius: var(--sn-radius);
            box-shadow: var(--sn-shadow);
            padding: 18px 18px 16px;
        }
        .sn-detail-head {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 14px;
            border-bottom: 1px solid var(--sn-border);
        }
        .sn-detail-kicker {
            color: var(--sn-muted);
            font-size: 10px;
            font-weight: 750;
            letter-spacing: 0.12em;
        }
        .sn-detail-node {
            color: var(--sn-text);
            font-size: 22px;
            font-weight: 780;
            line-height: 1.3;
            margin-top: 2px;
        }
        .sn-rank-badge {
            flex: 0 0 auto;
            padding: 5px 9px;
            border-radius: 999px;
            background: var(--sn-brand-soft);
            color: #1D4ED8;
            font-size: 11px;
            font-weight: 750;
            white-space: nowrap;
        }
        .sn-detail-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 0;
            margin-top: 10px;
        }
        .sn-detail-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 14px;
            padding: 7px 0;
            border-bottom: 1px solid #F1F5F9;
        }
        .sn-detail-row:last-child {
            border-bottom: 0;
        }
        .sn-detail-row span {
            color: var(--sn-muted);
            font-size: 12px;
        }
        .sn-detail-row strong {
            color: var(--sn-text);
            font-size: 13px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            text-align: right;
            overflow-wrap: anywhere;
        }
        .sn-structure-summary {
            margin-top: 12px;
            padding: 11px 12px;
            border-left: 3px solid var(--sn-brand);
            border-radius: 8px;
            background: #EFF6FF;
            color: #1E3A8A;
            font-size: 12px;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    st.sidebar.markdown(
        """
        <div class="sn-sidebar-brand">
          <div class="sn-sidebar-kicker">Social Graph Intelligence</div>
          <div class="sn-sidebar-name">结构分析工作台</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_app_header(
    page_title: str,
    dataset_label: str,
    formal_mode: bool,
    *,
    quality_passed=None,
    quality_total=None,
    quality_ok=None,
) -> None:
    dataset_text = (
        "%s · 1%% 边抽样" % dataset_label
        if dataset_label == "LiveJournal"
        else "%s · 全量" % dataset_label
    )
    mode_chip = (
        '<span class="sn-chip sn-chip-brand">正式展示</span>'
        if formal_mode
        else '<span class="sn-chip">调试模式</span>'
    )
    quality_chip = ""
    if quality_total is not None and quality_passed is not None:
        status = "PASS" if quality_ok else "CHECK"
        css = "sn-chip-success" if quality_ok else "sn-chip-danger"
        quality_chip = (
            '<span class="sn-chip %s">质量门禁 %s/%s %s</span>'
            % (css, int(quality_passed), int(quality_total), status)
        )
    st.markdown(
        """
        <div class="sn-app-header">
          <div class="sn-header-left">
            <div class="sn-eyebrow">SOCIAL GRAPH INTELLIGENCE</div>
            <div class="sn-page-title">%s</div>
          </div>
          <div class="sn-header-right">
            <span class="sn-chip">%s</span>
            %s
            %s
          </div>
        </div>
        """
        % (html.escape(page_title), html.escape(dataset_text), mode_chip, quality_chip),
        unsafe_allow_html=True,
    )


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, numbers.Real):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
    number = float(value)
    return number if math.isfinite(number) else None


def format_integer(value) -> str:
    number = _number(value)
    if number is None:
        return MISSING_TEXT
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.4f}".rstrip("0").rstrip(".")


def format_nmi(value) -> str:
    number = _number(value)
    return MISSING_TEXT if number is None else f"{number:.4f}"


def format_decimal(value) -> str:
    number = _number(value)
    if number is None:
        return MISSING_TEXT
    return f"{number:,.4f}".rstrip("0").rstrip(".")


def format_percent(value) -> str:
    number = _number(value)
    return MISSING_TEXT if number is None else f"{number:.2%}"


def format_range(minimum, maximum, formatter=format_decimal) -> str:
    if _number(minimum) is None or _number(maximum) is None:
        return MISSING_TEXT
    if _number(minimum) == _number(maximum):
        return formatter(minimum)
    return f"{formatter(minimum)} ~ {formatter(maximum)}"


def empty_state(source=None, message: str = MISSING_TEXT) -> bool:
    """统一空结果展示；正式模式下隐藏，调试模式显示来源。"""
    if _FORMAL_MODE:
        return False
    st.info(message)
    if source:
        sources = source if isinstance(source, (list, tuple)) else [source]
        st.caption("缺少 " + "、".join(str(item) for item in sources))
    return True


def render_page_error(module_name: str, error) -> None:
    st.error("页面模块加载或渲染失败")
    st.caption(f"{module_name}：{type(error).__name__}: {error}")


def pending_page_state(title: str, owner: str, module_name: str) -> bool:
    """调试模式下说明尚未接入的页面，正式模式不占主视觉。"""
    if _FORMAL_MODE:
        return False
    st.info(f"{title} 尚未接入")
    st.caption(
        f"负责人：{owner}；约定模块：{module_name}，需实现 render(dataset) 接口。"
    )
    return True


def scope_line(text: str) -> None:
    st.markdown(
        '<div class="sn-scope-line"><span class="sn-scope-dot"></span>'
        '<span class="sn-scope-label">统计范围</span>'
        "<span>%s</span></div>" % html.escape(str(text)),
        unsafe_allow_html=True,
    )


def source_caption(sources, prefix: str = "数据来源") -> None:
    if not sources:
        return
    items = sources if isinstance(sources, (list, tuple)) else [sources]
    st.caption(f"{prefix}：" + "、".join(str(item) for item in items))


def render_plotly(fig, container=None):
    """Render Plotly with one global config: no logo, hover-only modebar."""
    target = st if container is None else container
    try:
        return target.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
        )
    except TypeError:
        return target.plotly_chart(
            fig,
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )


def style_figure(fig, height: int = 380):
    title_text = fig.layout.title.text if fig.layout.title else None
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        colorway=PLOTLY_COLORS,
        font={
            "family": (
                "Microsoft YaHei, PingFang SC, Noto Sans SC, "
                "Segoe UI, sans-serif"
            ),
            "color": THEME["body"],
            "size": 12,
        },
        title={
            "text": title_text or "",
            "x": 0.0,
            "xanchor": "left",
            "font": {"color": THEME["text"], "size": 17},
        },
        margin={"l": 80, "r": 24, "t": 72, "b": 58},
        legend={
            "title": {"text": ""},
            "font": {"color": THEME["body"], "size": 11},
            "bgcolor": "rgba(255,255,255,0.76)",
        },
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": THEME["border"],
            "font": {"color": THEME["text"], "size": 12},
        },
    )
    fig.update_xaxes(
        gridcolor=THEME["grid"],
        zerolinecolor=THEME["border"],
        linecolor=THEME["border"],
        tickfont={"color": "#475569", "size": 11},
        title_font={"color": "#475569", "size": 12},
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=THEME["grid"],
        zerolinecolor=THEME["border"],
        linecolor=THEME["border"],
        tickfont={"color": "#475569", "size": 11},
        title_font={"color": "#475569", "size": 12},
        automargin=True,
    )
    return fig
