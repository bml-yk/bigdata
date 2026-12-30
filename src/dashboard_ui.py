# -*- coding: utf-8 -*-
"""D 维护的大屏公共样式、格式化和空结果提示。

页面模块只依赖这里的公共组件，不再各自维护一套颜色、格式和错误提示。
"""
from __future__ import annotations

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
        layout="wide",
        initial_sidebar_state="expanded",
    )


def apply_global_style() -> None:
    """所有页面共享的深色结构和指标卡样式。"""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top, #102a43 0, #07111f 48%, #050b14 100%);
        }
        [data-testid="stHeader"] {background: rgba(0,0,0,0);}
        [data-testid="stMetric"] {
            background: rgba(15, 35, 58, 0.88);
            border: 1px solid #1d4e6f;
            border-radius: 10px;
            padding: 14px 18px;
        }
        [data-testid="stMetricValue"] {color: #67e8f9;}
        [data-testid="stMetricLabel"] {color: #bfdbfe;}
        .stTabs [role="tablist"] {gap: 12px;}
        .stTabs [role="tab"] {
            background: rgba(15, 35, 58, 0.7);
            border-radius: 8px;
            padding-left: 20px;
            padding-right: 20px;
            color: #dbeafe !important;
        }
        .stTabs [role="tab"] * {color: #dbeafe !important;}
        .stTabs [aria-selected="true"],
        .stTabs [aria-selected="true"] * {color: #67e8f9 !important;}
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3 {
            color: #e0f2fe !important;
        }
        [data-testid="stMain"] .stMarkdown,
        [data-testid="stMain"] [data-testid="stCaptionContainer"] {
            color: #cbd5e1 !important;
        }
        </style>
        """,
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
    st.markdown(f"**统计范围：** {text}")


def source_caption(sources, prefix: str = "数据来源") -> None:
    if not sources:
        return
    items = sources if isinstance(sources, (list, tuple)) else [sources]
    st.caption(f"{prefix}：" + "、".join(str(item) for item in items))


def style_figure(fig, height: int = 380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#dbeafe"},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        legend={"title": {"text": ""}},
    )
    fig.update_xaxes(gridcolor="#1e3a5f", zerolinecolor="#1e3a5f")
    fig.update_yaxes(gridcolor="#1e3a5f", zerolinecolor="#1e3a5f")
    return fig
