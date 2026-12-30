# -*- coding: utf-8 -*-
"""共享格式化和空结果提示的离线测试。"""
from src import dashboard_ui as ui


def test_formatters_handle_numbers_missing_and_non_finite_values():
    assert ui.format_integer(4039) == "4,039"
    assert ui.format_integer(12.0) == "12"
    assert ui.format_integer(None) == "暂无结果"
    assert ui.format_integer(float("nan")) == "暂无结果"
    assert ui.format_decimal(43.691) == "43.691"
    assert ui.format_decimal("bad") == "暂无结果"
    assert ui.format_percent(0.9975) == "99.75%"
    assert ui.format_range(3, 3, ui.format_integer) == "3"
    assert ui.format_range(3, 10, ui.format_integer) == "3 ~ 10"


def test_empty_state_defaults_to_hidden_and_debug_shows_source(monkeypatch):
    calls = []
    monkeypatch.setattr(ui.st, "info", lambda message: calls.append(("info", message)))
    monkeypatch.setattr(
        ui.st, "caption", lambda message: calls.append(("caption", message))
    )

    try:
        ui.set_formal_mode(True)
        assert ui.empty_state("results/missing.json") is False
        assert calls == []

        ui.set_formal_mode(False)
        assert ui.empty_state("results/missing.json") is True
        assert ("info", "暂无结果") in calls
        assert ("caption", "缺少 results/missing.json") in calls
    finally:
        ui.set_formal_mode(True)
