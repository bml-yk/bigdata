# -*- coding: utf-8 -*-
"""B 页面（圈层与社区 / 连接与核心结构）的离线单元测试。

不写入 results/graph_views/：用 tmp_path 构造临时图视图并 monkeypatch
`_b_shared.GRAPH_VIEWS_DIR`，验证：
- 分组着色图（重叠圈子、>11 类归并为其他分组）与 core_number 着色图；
- A 的图视图缺失时页面显示“暂无结果”且不抛异常；
- 存在合法图视图时两个页面能正常渲染，不抛异常。
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src import dashboard_ui as ui  # noqa: E402
from src.dashboard_pages import _b_shared as shared  # noqa: E402


def _node(node_id, x, y, memberships, core=None, focus=False, kind="person"):
    attrs = {}
    if core is not None:
        attrs["core_number"] = core
    return {
        "id": node_id, "source_id": node_id.rsplit(":", 1)[-1], "label": node_id.rsplit(":", 1)[-1],
        "kind": kind, "degree": 2, "is_focus": focus, "memberships": memberships,
        "attributes": attrs, "x": x, "y": y,
    }


def _sample_view(dataset="facebook", n_groups=3):
    nodes = []
    edges = []
    for i in range(12):
        group = "c%d" % (i % n_groups)
        if i % 3 == 0:
            circles = ["circleA", "circleB"]
        elif i % 3 == 1:
            circles = "circleB"
        else:
            circles = "circleA"
        memberships = {"louvain": group, "circle": circles}
        nodes.append(_node("%s:n%d" % (dataset, i), i * 0.1, i * 0.05, memberships,
                           core=i % 4, focus=(i == 0)))
    for i in range(11):
        edges.append({"source": "%s:n%d" % (dataset, i), "target": "%s:n%d" % (dataset, i + 1), "weight": 1.0})
    groups = [{"id": "c%d" % g, "label": "社区 %d" % g, "size": 12 // n_groups} for g in range(n_groups)]
    return {
        "schema_version": "1.0", "dataset": dataset, "view_id": "ego_698",
        "view_kind": "node_network", "directed": False,
        "scope": {"tag": dataset, "scope": "full", "visual_sample": False,
                  "selection": "测试视图（12 节点）", "sample_frac": 1.0, "sample_mode": None,
                  "ego": 698 if dataset == "facebook" else None, "focus_group": None},
        "layout": {"engine": "test", "seed": 1, "iterations": 10, "coordinates": "normalized"},
        "groupings": [
            {"id": "louvain", "name": "Louvain 社区", "kind": "partition", "groups": groups},
            {"id": "circle", "name": "人工圈子", "kind": "overlapping",
             "groups": [{"id": "circleA", "label": "圈子 A", "size": 12},
                        {"id": "circleB", "label": "圈子 B", "size": 4}]},
        ],
        "nodes": nodes, "edges": edges,
        "view_summary": {"nodes": len(nodes), "edges": len(edges)},
    }


def test_build_grouping_figure_overlapping_keeps_all_memberships_in_hover():
    view = _sample_view()
    fig = shared.build_grouping_figure(view, grouping_id="circle")
    # 第 1 条是边，其余为节点散点
    node_traces = fig.data[1:]
    assert len(node_traces) == 2  # circleA / circleB（节点按首个圈子着色）
    hover = " ".join(text for trace in node_traces for text in trace.text)
    assert "circleA" in hover and "circleB" in hover
    # 重叠节点（3 的倍数）只按首个圈子 circleA 着色，其余按唯一圈子
    assert len(node_traces[0].x) == 8  # circleA: i%3==0 与 i%3==2
    assert len(node_traces[1].x) == 4  # circleB: i%3==0 与 i%3==1
    # 重叠节点的悬停文本同时包含两个圈子
    hover_texts = list(node_traces[0].text)
    assert any("circleA" in t and "circleB" in t for t in hover_texts)


def test_build_grouping_figure_merges_tail_groups_into_other():
    view = _sample_view(n_groups=13)
    fig = shared.build_grouping_figure(view, grouping_id="louvain")
    node_traces = fig.data[1:]
    names = [trace.name for trace in node_traces]
    assert "其他分组" in names
    # 11 个独立类别 + 1 个“其他分组”（12 个节点里出现 >11 类，第 12 类是其他）
    assert len(node_traces) <= 12


def test_build_grouping_figure_unknown_grouping_returns_empty():
    fig = shared.build_grouping_figure(_sample_view(), grouping_id="missing")
    assert len(fig.data) == 0


def test_build_core_figure_colors_by_core_number():
    view = _sample_view()
    fig = shared.build_core_figure(view)
    assert fig is not None
    trace = fig.data[-1]
    assert list(trace.marker.color) == [0.0, 1.0, 2.0, 3.0] * 3
    assert trace.marker.cmin == 0 and trace.marker.cmax == 3
    # 没有 core_number 字段时返回 None，由页面降级显示提示
    for node in view["nodes"]:
        node["attributes"] = {}
    assert shared.build_core_figure(view) is None


def _write_fake_graph_views(base, dataset):
    view = _sample_view(dataset)
    if dataset == "livejournal":
        view["view_id"] = "livejournal_community_meta"
        view["view_kind"] = "community_meta"
        view["directed"] = True
        view["scope"].update({"tag": "livejournal_e1", "scope": "sample", "sample_frac": 0.01,
                              "sample_mode": "edge", "ego": None,
                              "selection": "重点社区 12 个的元网络（测试）"})
    ds_dir = base / dataset
    (ds_dir / "views").mkdir(parents=True, exist_ok=True)
    (ds_dir / "views" / "view.json").write_text(json.dumps(view, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": "1.0", "dataset": dataset,
        "graph_type": "undirected" if dataset == "facebook" else "directed",
        "default_view": view["view_id"],
        "views": [{
            "id": view["view_id"], "title": "测试视图", "path": "views/view.json",
            "view_kind": view["view_kind"], "nodes": len(view["nodes"]), "edges": len(view["edges"]),
            "recommended": True, "scope": view["scope"],
        }],
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _run_page(page, dataset):
    script = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from src.dashboard_pages import community, core\n"
        "(community if %r == 'community' else core).render(%r)\n"
    ) % (str(ROOT), page, dataset)
    # 3s 是 Streamlit AppTest 默认值；Windows 冷启动（streamlit/plotly/pandas 导入）
    # 在本机即超过 3s，放宽等待上限但不改变任何断言。
    return AppTest.from_string(script, default_timeout=30).run()


@pytest.mark.parametrize("page,dataset", [
    ("community", "facebook"), ("community", "livejournal"),
    ("core", "facebook"), ("core", "livejournal"),
])
def test_pages_without_graph_views_hide_empty_state_in_formal_mode(tmp_path, monkeypatch, page, dataset):
    monkeypatch.setattr(shared, "GRAPH_VIEWS_DIR", tmp_path / "graph_views")
    ui.set_formal_mode(True)
    at = _run_page(page, dataset)
    assert not at.exception
    # 正式模式复用 D 的 ui.empty_state：不显示“暂无结果”，也不露出缺失技术说明
    assert "暂无结果" not in [item.value for item in at.info]
    assert not any("尚未找到" in item.value for item in at.caption)
    assert len(at.subheader) >= 1  # 正式结果仍正常展示

    ui.set_formal_mode(False)
    at_debug = _run_page(page, dataset)
    assert not at_debug.exception
    assert "暂无结果" in [item.value for item in at_debug.info]
    assert any("graph_views" in item.value for item in at_debug.caption)


@pytest.mark.parametrize("page,dataset", [
    ("community", "facebook"), ("community", "livejournal"),
    ("core", "facebook"), ("core", "livejournal"),
])
def test_pages_render_with_valid_graph_views(tmp_path, monkeypatch, page, dataset):
    base = tmp_path / "graph_views"
    _write_fake_graph_views(base, dataset)
    monkeypatch.setattr(shared, "GRAPH_VIEWS_DIR", base)
    ui.set_formal_mode(True)
    at = _run_page(page, dataset)
    assert not at.exception
    assert "暂无结果" not in [item.value for item in at.info]
    # 页面标题/口径说明正常输出
    assert len(at.subheader) >= 1
    assert any("统计范围" in item.value for item in at.markdown)


def test_community_page_rejects_path_escape(tmp_path, monkeypatch):
    base = tmp_path / "graph_views"
    ds_dir = base / "facebook"
    ds_dir.mkdir(parents=True)
    outside = tmp_path / "evil.json"
    outside.write_text(json.dumps(_sample_view(), ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": "1.0", "dataset": "facebook", "graph_type": "undirected",
        "default_view": "ego_698",
        "views": [{"id": "ego_698", "title": "越界", "path": "../evil.json",
                   "view_kind": "node_network", "nodes": 12, "edges": 11,
                   "recommended": True, "scope": _sample_view()["scope"]}],
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(shared, "GRAPH_VIEWS_DIR", base)
    ui.set_formal_mode(True)
    at = _run_page("community", "facebook")
    assert not at.exception
    assert "暂无结果" not in [item.value for item in at.info]

    ui.set_formal_mode(False)
    at_debug = _run_page("community", "facebook")
    assert not at_debug.exception
    assert "暂无结果" in [item.value for item in at_debug.info]


def _run_public_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_public_app_entry_renders_b_pages_in_formal_and_debug_mode():
    ui.set_formal_mode(True)
    at = _run_public_app()
    assert not at.exception
    # A/B/C/D/E、领结、传播、Spark 实验室、聚集与增量图模块合入后，
    # 正式模式至少显示十一个已接入页面；用包含判断和下限避免后续合并反复修改测试。
    assert {
        "网络全景",
        "有向领结结构",
        "网络韧性实验",
        "信息传播模拟",
        "Spark 优化实验室",
        "社交关系聚集特征",
        "节点与影响力",
        "圈层与社区",
        "连接与核心结构",
        "增量图更新与故障恢复",
        "数据与计算",
    } <= {tab.label for tab in at.tabs}
    metrics = {metric.label: metric.value for metric in at.metric}
    ready_count, total_pages = (
        part.strip() for part in metrics["已接入页面"].split("/")
    )
    assert total_pages == "12"
    assert int(ready_count) >= 11
    assert metrics["全图节点"] == "4,039"
    assert metrics["全图边"] == "88,234"
    assert metrics["最大 core"] == "115"
    assert all("暂无结果" not in item.value for item in at.info)
    # A 的真实 facebook 图视图已存在：B 圈层与社区页正常出现视图选择器
    assert any("展示视图（A 裁剪的展示视图" in box.label for box in at.selectbox)

    at.sidebar.selectbox[0].set_value("livejournal")
    at.run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["样本节点"] == "853,397"
    assert metrics["LPA 社区数"] == "535,279"
    assert metrics["最大社区"] == "1,092（0.13%）"
    assert metrics["最大 core"] == "5"
    assert metrics["最大 core 节点数"] == "259（0.03%）"
    assert all("暂无结果" not in item.value for item in at.info)

    # 调试模式：显示全部 12 个页签；尚未合并的规划模块显示待接入说明。
    at.sidebar.checkbox[0].set_value(False)
    at.run()
    assert not at.exception
    assert {
        "网络全景",
        "有向领结结构",
        "节点与影响力",
        "圈层与社区",
        "连接与核心结构",
        "增量图更新与故障恢复",
        "数据与计算",
    } <= {tab.label for tab in at.tabs}
    info_text = [item.value for item in at.info]
    assert any("暂无结果" in item for item in info_text)
    assert any("尚未接入" in item for item in info_text)
    assert any("core_number" in item.value for item in at.caption)
