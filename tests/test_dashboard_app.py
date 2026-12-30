# -*- coding: utf-8 -*-
"""大屏 App 渲染冒烟测试：两个数据集切换均不得抛异常。"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _metric_values(at):
    return [metric.value for metric in at.metric]


def test_app_renders_facebook():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    values = _metric_values(at)
    assert "4,039" in values
    assert "88,234" in values
    assert "1,045" in values


def test_app_switches_to_livejournal_directed():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    at.sidebar.selectbox[0].set_value("livejournal")
    at.run()
    assert not at.exception
    values = _metric_values(at)
    assert "4,847,571" in values
    assert "68,993,773" in values
    assert "20,293" in values
    assert "13,906" in values
    # 有向总览不应再出现无向口径的“平均度”指标
    assert "平均出度" in {metric.label for metric in at.metric}
