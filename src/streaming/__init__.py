# -*- coding: utf-8 -*-
"""模块 7：增量图更新与故障恢复。

公共入口：
- protocol：事件协议、校验、关系键与分区；
- state：版本合并、去重、边状态、度数、互惠和固定社区计数；
- checkpoint：状态 Checkpoint 的原子保存、校验与恢复；
- reconcile：流批对账；
- pipeline：真实基线 + 合成故障事件的可复现实验；
- page_interface：故障实验页面数据接口。
"""
from __future__ import annotations

__all__ = ["MODULE_ID", "PROTOCOL_VERSION"]

MODULE_ID = "module_7_incremental_graph"
PROTOCOL_VERSION = "1.0"
