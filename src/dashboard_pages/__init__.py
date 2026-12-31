# -*- coding: utf-8 -*-
"""大屏页面模块注册表。

页面模块只实现 ``render(dataset)``，由 app.py 通过本注册表接入。
模块文件尚未合并时标记为 pending，不伪造页面内容或业务数字。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class PageSpec:
    id: str
    title: str
    owner: str
    module: str


@dataclass(frozen=True)
class PageRegistration:
    spec: PageSpec
    status: str
    render: Callable[[str], Any] | None = None
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.status == "ready" and self.render is not None

    @property
    def pending(self) -> bool:
        return self.status == "pending"

    @property
    def broken(self) -> bool:
        return self.status == "error"


PAGE_SPECS = (
    PageSpec("overview", "网络全景", "A", "src.dashboard_pages.overview"),
    PageSpec("bowtie", "有向领结结构", "组长", "src.dashboard_pages.bowtie"),
    PageSpec("resilience", "网络韧性实验", "E", "src.dashboard_pages.resilience"),
    PageSpec("propagation", "信息传播模拟", "C", "src.dashboard_pages.propagation"),
    PageSpec("aggregation", "社交关系聚集特征", "B", "src.dashboard_pages.aggregation"),
    PageSpec("link_prediction", "链路预测实验", "F", "src.dashboard_pages.link_prediction"),
    PageSpec("spark_lab", "Spark 优化实验室", "D", "src.dashboard_pages.spark_lab"),
    PageSpec("incremental", "增量图更新与故障恢复", "A", "src.dashboard_pages.incremental"),
    PageSpec("influence", "节点与影响力", "C", "src.dashboard_pages.influence"),
    PageSpec("community", "圈层与社区", "B", "src.dashboard_pages.community"),
    PageSpec("core", "连接与核心结构", "B", "src.dashboard_pages.core"),
    PageSpec("data_ops", "数据与计算", "D", "src.dashboard_pages.data_ops"),
)


def _is_missing_own_module(spec: PageSpec, exc: ModuleNotFoundError) -> bool:
    missing = exc.name or ""
    return missing == spec.module or spec.module.startswith(missing + ".")


def load_page_registrations(
    module_importer: Callable[[str], Any] = import_module,
) -> list[PageRegistration]:
    registrations = []
    for spec in PAGE_SPECS:
        try:
            module = module_importer(spec.module)
        except ModuleNotFoundError as exc:
            if _is_missing_own_module(spec, exc):
                registrations.append(PageRegistration(spec, "pending"))
            else:
                message = f"{type(exc).__name__}: {exc}"
                registrations.append(PageRegistration(spec, "error", error=message))
            continue
        except Exception as exc:  # 模块导入错误不能拖垮整个大屏
            message = f"{type(exc).__name__}: {exc}"
            registrations.append(PageRegistration(spec, "error", error=message))
            continue

        render = getattr(module, "render", None)
        if not callable(render):
            registrations.append(
                PageRegistration(
                    spec,
                    "error",
                    error="模块未提供可调用的 render(dataset) 接口",
                )
            )
        else:
            registrations.append(PageRegistration(spec, "ready", render=render))
    return registrations


def ready_pages(
    registrations: list[PageRegistration],
) -> list[PageRegistration]:
    return [item for item in registrations if item.ready]
