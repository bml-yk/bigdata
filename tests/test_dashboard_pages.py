# -*- coding: utf-8 -*-
"""页面注册表行为测试：不依赖尚未合并的 A/B/C 页面文件。"""
from types import SimpleNamespace

from src.dashboard_pages import PAGE_SPECS, load_page_registrations, ready_pages


def _missing(name):
    raise ModuleNotFoundError(f"No module named {name!r}", name=name)


def test_registry_keeps_official_order_and_marks_missing_owners_pending():
    def importer(name):
        if name == "src.dashboard_pages.data_ops":
            return SimpleNamespace(render=lambda dataset: dataset)
        return _missing(name)

    registrations = load_page_registrations(importer)

    assert [item.spec for item in registrations] == list(PAGE_SPECS)
    assert [(item.spec.id, item.spec.owner) for item in registrations] == [
        ("overview", "A"),
        ("bowtie", "组长"),
        ("resilience", "E"),
        ("propagation", "C"),
        ("aggregation", "B"),
        ("link_prediction", "F"),
        ("spark_lab", "D"),
        ("incremental", "A"),
        ("influence", "C"),
        ("community", "B"),
        ("core", "B"),
        ("data_ops", "D"),
    ]
    assert [item.spec.id for item in registrations if item.pending] == [
        "overview",
        "bowtie",
        "resilience",
        "propagation",
        "aggregation",
        "link_prediction",
        "spark_lab",
        "incremental",
        "influence",
        "community",
        "core",
    ]
    assert [item.spec.id for item in ready_pages(registrations)] == ["data_ops"]


def test_registry_distinguishes_missing_page_from_missing_dependency():
    def importer(name):
        if name == "src.dashboard_pages.data_ops":
            return SimpleNamespace(render=lambda dataset: None)
        if name == "src.dashboard_pages.overview":
            raise ModuleNotFoundError("No module named 'networkx'", name="networkx")
        return _missing(name)

    registrations = load_page_registrations(importer)
    overview = next(item for item in registrations if item.spec.id == "overview")

    assert overview.broken is True
    assert "networkx" in overview.error
    assert next(
        item for item in registrations if item.spec.id == "influence"
    ).pending


def test_registry_rejects_module_without_callable_render_interface():
    def importer(name):
        if name == "src.dashboard_pages.data_ops":
            return SimpleNamespace(render="not callable")
        return _missing(name)

    registrations = load_page_registrations(importer)
    data_ops = next(
        item for item in registrations if item.spec.id == "data_ops"
    )

    assert data_ops.broken is True
    assert "render(dataset)" in data_ops.error
    assert ready_pages(registrations) == []
