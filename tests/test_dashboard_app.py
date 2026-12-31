# -*- coding: utf-8 -*-
"""D 公共入口与“数据与计算”页面的 Streamlit 冒烟测试。"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import dashboard_data as data
from src import dashboard_pages
from src.dashboard_pages import PageRegistration, PageSpec


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _metric_map(at):
    return {metric.label: metric.value for metric in at.metric}


def _nav_labels(at):
    return set(at.sidebar.radio[0].options)


def test_app_renders_public_shell_and_facebook_data_ops():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()

    assert not at.exception
    tab_labels = _nav_labels(at)
    assert {
        "网络全景",
        "有向领结结构",
        "节点与影响力",
        "圈层与社区",
        "连接与核心结构",
        "数据与计算",
    } <= tab_labels
    values = _metric_map(at)
    assert values["节点数"] == "4,039"
    assert values["边数"] == "88,234"
    assert values["最大度"] == "1,045"
    md = " ".join(item.value for item in at.markdown)
    assert "SOCIAL GRAPH INTELLIGENCE" in md
    assert "质量门禁 16/16 PASS" in md

    at.sidebar.radio[0].set_value("data_ops")
    at.run()
    values = _metric_map(at)
    assert values["验收状态"] == "PASS"
    assert values["通过项"] == "16"
    ready_text = values["已接入页面"].split("/")[0].strip()
    assert int(ready_text) >= 6


def test_app_switches_to_livejournal_directed_scope():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].set_value("livejournal")
    at.run()

    assert not at.exception
    values = _metric_map(at)
    assert values["节点数"] == "4,847,571"
    assert values["边数"] == "68,993,773"
    assert values["图类型"] == "有向"
    assert values["最大出度"] == "20,293"
    assert values["最大入度"] == "13,906"
    assert values["当前焦点节点"] == "10009"


def test_formal_mode_hides_missing_results_and_debug_mode_shows_them(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(data, "RESULTS_DIR", tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    # 正式模式隐藏待接入模块，也不显示“暂无结果”占位；包含判断兼容后续 C 页面合并
    assert {"网络全景", "圈层与社区", "连接与核心结构", "数据与计算"} <= _nav_labels(at)
    assert all("暂无结果" not in item.value for item in at.info)

    at.sidebar.checkbox[0].set_value(False)
    at.run()
    assert not at.exception
    assert at.sidebar.radio[0].options == [
        "网络全景",
        "有向领结结构",
        "网络韧性实验",
        "信息传播模拟",
        "社交关系聚集特征",
        "链路预测实验",
        "Spark 优化实验室",
        "增量图更新与故障恢复",
        "节点与影响力",
        "圈层与社区",
        "连接与核心结构",
        "数据与计算",
    ]
    info_text = [item.value for item in at.info]
    assert any("暂无结果" in item for item in info_text)
    # 12 个规划模块均已接入，调试模式不再出现“尚未接入”占位说明。
    assert not any("尚未接入" in item for item in info_text)


def test_malformed_pagerank_and_missing_results_fail_closed(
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
    at.sidebar.radio[0].set_value("data_ops")
    at.run()
    assert not at.exception
    assert all("暂无结果" not in item.value for item in at.info)

    at.sidebar.checkbox[0].set_value(False)
    at.run()
    assert not at.exception
    assert any("暂无结果" in item.value for item in at.info)


def test_pagerank_summary_alone_still_renders_its_source(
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
    at.sidebar.radio[0].set_value("data_ops")
    at.run()

    assert not at.exception
    assert any(
        "results/livejournal_pagerank_scale_summary.json" in item.value
        for item in at.caption
    )


def test_browser_page_and_module_errors_are_contained(monkeypatch):
    def broken_render(dataset):
        raise RuntimeError(f"render failed for {dataset}")

    registrations = [
        PageRegistration(
            PageSpec("broken", "坏模块", "B", "src.dashboard_pages.broken"),
            "error",
            error="ImportError: missing dependency",
        ),
        PageRegistration(
            PageSpec("broken_render", "渲染失败", "A", "src.dashboard_pages.broken_render"),
            "ready",
            render=broken_render,
        ),
    ]
    monkeypatch.setattr(
        dashboard_pages,
        "load_page_registrations",
        lambda: registrations,
    )

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()

    assert not at.exception
    assert {"坏模块", "渲染失败"} <= _nav_labels(at)
    assert len(at.error) == 1
    captions = [item.value for item in at.caption]
    assert any("missing dependency" in item for item in captions)
    at.sidebar.radio[0].set_value("broken_render")
    at.run()
    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("render failed for facebook" in item for item in captions)
