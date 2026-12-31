# -*- coding: utf-8 -*-
"""Module 1 page rendering tests."""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.dashboard_pages import bowtie as page


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run(dataset: str):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages.bowtie import render\n"
        "render(%r)\n"
    ) % (str(ROOT), dataset)
    return AppTest.from_string(script, default_timeout=60).run()


def test_bowtie_page_renders_real_livejournal_sample():
    app = _run("livejournal")
    assert not app.exception
    assert "有向领结结构：LiveJournal" in {
        item.value for item in app.subheader
    }
    labels = {metric.label for metric in app.metric}
    assert {
        "输入节点",
        "主 SCC 节点",
        "SCC 强连通核心",
        "IN 上游",
        "OUT 下游",
        "Disconnected 断开区域",
    } <= labels
    visible_text = " ".join(
        [item.value for item in app.caption]
        + [item.value for item in app.markdown]
    )
    assert "1% 边抽样" in visible_text
    assert "真实信息转发" in visible_text


def test_bowtie_page_rejects_undirected_facebook_explicitly():
    app = _run("facebook")
    assert not app.exception
    assert any(
        "只适用于 LiveJournal" in item.value
        for item in app.info
    )


def test_bowtie_figure_contains_all_regions_and_nonzero_cross_links():
    summary = {
        "scope": {"graph_scope": "sample", "sample_frac": 0.01},
        "result": {
            "regions": [
                {"region": region, "node_count": index + 1}
                for index, region in enumerate(page.REGION_ORDER)
            ],
            "flows": [
                {"source_region": "in", "target_region": "core", "edge_count": 3},
                {"source_region": "core", "target_region": "out", "edge_count": 4},
            ],
        },
    }
    figure = page.build_bowtie_figure(summary)
    assert figure.data[0].type == "sankey"
    assert list(figure.data[0].link.value) == [3, 4]
