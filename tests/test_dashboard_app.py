# -*- coding: utf-8 -*-
"""大屏 App 渲染冒烟测试：两个数据集切换均不得抛异常。"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import dashboard_data as data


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


def test_app_survives_missing_scale_and_malformed_pagerank(
    tmp_path, monkeypatch
):
    scale = tmp_path / "livejournal_scale_localall.csv"
    scale.write_text(
        "dataset,master,frac,edges,seconds,edges_per_sec\n"
        "livejournal,local[*],1,68993773,10.26,6724359\n",
        encoding="utf-8",
    )
    (tmp_path / "livejournal_pagerank_scale_summary.json").write_text(
        "{broken", encoding="utf-8"
    )
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value("livejournal")
    at.run()

    assert not at.exception
    # 正式展示模式不保留“暂无结果”占位。
    assert all("暂无结果" not in item.value for item in at.info)

    at.sidebar.checkbox[0].set_value(False)
    at.run()

    assert not at.exception
    assert any("暂无结果" in item.value for item in at.info)


def test_pagerank_renders_when_historical_scale_file_is_missing(
    tmp_path, monkeypatch
):
    summary = tmp_path / "livejournal_pagerank_scale_summary.json"
    summary.write_text(
        '{"parameters":{"max_iter":1,"repeats":3},'
        '"machine":{"local_star_effective_parallelism":8,'
        '"logical_cpus":32},"scale":[],"parallel":[],"shuffle":[],'
        '"conclusions":[]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value("livejournal")
    at.run()

    assert not at.exception
    assert any(
        "results/livejournal_pagerank_scale_summary.json" in item.value
        for item in at.caption
    )


def test_livejournal_degree_chart_survives_missing_summary(
    tmp_path, monkeypatch
):
    for direction in ("in", "out"):
        (tmp_path / f"livejournal_degree_dist_{direction}.csv").write_text(
            "dataset,direction,degree,node_count\n"
            f"livejournal,{direction},1,10\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value("livejournal")
    at.run()

    assert not at.exception
    assert "入度 / 出度分布图" in {
        header.value for header in at.subheader
    }
    assert all("暂无结果" not in item.value for item in at.info)
