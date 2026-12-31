# -*- coding: utf-8 -*-
"""Streamlit tests for A's network panorama page."""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run(dataset: str):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.overview import render\n"
        "render(%r)\n"
    ) % (str(ROOT), dataset)
    return AppTest.from_string(script, default_timeout=60).run()


def test_facebook_overview_renders_real_graph():
    app = _run("facebook")
    assert not app.exception
    labels = {metric.label for metric in app.metric}
    assert {"节点数", "边数", "图类型", "最大度", "平均度"} <= labels
    assert "网络全景" in {item.value for item in app.subheader}
    assert any("社交网络结构图" in item.value for item in app.markdown)


def test_livejournal_overview_states_sample_scope():
    app = _run("livejournal")
    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "1%" in captions
    assert "视觉裁剪" in captions
    labels = {metric.label for metric in app.metric}
    assert {"最大出度", "最大入度"} <= labels


def test_overview_through_d_public_shell():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert {"网络全景", "数据与计算"} <= set(app.sidebar.radio[0].options)
