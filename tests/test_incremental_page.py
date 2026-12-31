# -*- coding: utf-8 -*-
"""模块 7 故障实验页面 Streamlit 测试。"""
from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.streaming import page_interface

ROOT = Path(__file__).resolve().parent.parent


def _run_script(body: str):
    script = "import sys\nsys.path.insert(0, %r)\n" % str(ROOT) + body
    return AppTest.from_string(script, default_timeout=60).run()


def test_incremental_page_renders_real_results():
    app = _run_script(
        "from src.dashboard_pages.incremental import render\n"
        "render('livejournal')\n"
    )
    assert not app.exception
    labels = {metric.label for metric in app.metric}
    assert {
        "实验状态",
        "有效边数",
        "节点数",
        "互惠关系数",
        "总差异数",
        "对账状态",
        "注入事件",
        "重复事件",
        "过期事件",
        "非法事件",
    } <= labels
    values = {metric.label: metric.value for metric in app.metric}
    assert values["实验状态"] == "PASS"
    assert values["对账状态"] == "对账通过"
    assert values["总差异数"] == "0"
    text = " ".join(
        [item.value for item in app.markdown]
        + [item.value for item in app.caption]
    )
    assert "合成事件实验" in text
    assert "livejournal_e1" in text
    assert "1%" in text
    assert "NaN" not in text
    assert any("注入模拟事件（测试）" == button.label for button in app.button)


def test_incremental_page_injection_button_respects_disable_flag(monkeypatch):
    monkeypatch.setenv("MODULE7_DISABLE_INJECTION", "1")
    app = _run_script(
        "from src.dashboard_pages.incremental import render\n"
        "render('livejournal')\n"
    )
    assert not app.exception
    button = [
        item for item in app.button if item.label == "注入模拟事件（测试）"
    ][0]
    assert getattr(button, "disabled", False) is True
    text = " ".join(item.value for item in app.caption)
    assert "MODULE7_DISABLE_INJECTION" in text or "不可用" in text


def test_incremental_page_hides_missing_result_in_formal_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(page_interface, "INCREMENTAL_DIR", tmp_path)
    app = _run_script(
        "from src import dashboard_ui as ui\n"
        "ui.set_formal_mode(True)\n"
        "from src.dashboard_pages.incremental import render\n"
        "render('livejournal')\n"
    )
    assert not app.exception
    assert all("暂无结果" not in item.value for item in app.info)

    app_debug = _run_script(
        "from src import dashboard_ui as ui\n"
        "ui.set_formal_mode(False)\n"
        "from src.dashboard_pages.incremental import render\n"
        "render('livejournal')\n"
    )
    assert not app_debug.exception
    info_text = [item.value for item in app_debug.info]
    assert any("暂无结果" in item for item in info_text)
    caption_text = " ".join(item.value for item in app_debug.caption)
    assert "results/incremental/summary.json" in caption_text


def test_incremental_page_malformed_result_does_not_render_fake_numbers(
    tmp_path, monkeypatch
):
    (tmp_path / "summary.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "reconciliation.json").write_text("{}", encoding="utf-8")
    (tmp_path / "fault_scenarios.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(page_interface, "INCREMENTAL_DIR", tmp_path)
    app = _run_script(
        "from src import dashboard_ui as ui\n"
        "ui.set_formal_mode(False)\n"
        "from src.dashboard_pages.incremental import render\n"
        "render('livejournal')\n"
    )
    assert not app.exception
    assert any("暂无结果" in item.value for item in app.info)
    assert not app.metric
