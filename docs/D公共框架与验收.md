# D 公共框架与验收

## 目标与边界

D 维护 `app.py`、公共导航、共享样式、页面注册和“数据与计算”页，不修改算法结果、
图视图数值或 A/B/C 页面实现。页面只读取正式结果；缺失、损坏或尚未合并的模块不得用模拟数据填充。

## 公共结构

```text
app.py                              入口、数据集切换、正式模式、页签导航
src/dashboard_ui.py                 公共样式、数字格式、范围/来源、空结果、错误提示
src/dashboard_pages/__init__.py     固定顺序的页面注册表
src/dashboard_pages/data_ops.py     D 负责的“数据与计算”
```

注册顺序固定为：

```text
overview (A) -> influence (C) -> community (B) -> core (B) -> data_ops (D)
```

每个业务页面模块必须暴露：

```python
def render(dataset: str) -> None:
    ...
```

`dataset` 只可能是 `facebook` 或 `livejournal`。模块文件尚未合并时注册表标记 `pending`；
模块存在但缺少依赖或没有可调用的 `render` 时标记 `error`，错误只影响对应页签。

## 正式模式与调试模式

- 正式模式：只显示已接入页面和报错页面，隐藏待接入模块及空结果，避免空区域占主视觉。
- 调试模式：按五个目标页签展示未接入说明；空结果统一显示“暂无结果”和缺失的 `results/` 来源。

## “数据与计算”页

`src/dashboard_pages/data_ops.py` 包含三部分：

1. 数据范围与运行状态：节点、边、图类型、最大/平均度、范围标签、更新时间与来源；
2. 数据质量与验收：读取 `results/final_acceptance.json`，显示 PASS/FAIL、通过/失败项和明细；
3. 规模与性能：历史 count + groupBy 曲线，以及 LiveJournal PageRank 的规模、并行度和
   shuffle 调参结果。

所有结果先由 `src/dashboard_data.py` 读取并做关闭式失败处理。CSV 缺列、数值无法转换、
JSON 损坏或字段结构异常时不得抛到页面外。

## 模块 6：Spark 优化实验室

D 在公共框架之外的主责模块是 `spark_lab`：

- 计算：`src/network_lab/spark_experiments.py`；
- 页面：`src/dashboard_pages/spark_lab.py`；
- 测试：`tests/test_spark_lab.py`；
- 结果：`results/spark_lab/`；
- 说明：`docs/DSpark优化实验室.md`。

公共 `get_spark()` 只增加了向后兼容的可选 `extra_conf`，供本机 Event Log 等
应用级配置使用；既有调用行为不变。实验室页面只读正式运行结果，不在浏览器启动 Spark，
不把静态示例冒充实测。

## 测试

```powershell
python -m compileall -q app.py src tests
python -m pytest tests -q
python src/check_results.py
```

`tests/test_dashboard_app.py` 使用 Streamlit `AppTest` 验证双数据集、正式/调试模式、
缺失结果和损坏文件；`tests/test_dashboard_pages.py` 验证注册顺序、待接入、依赖错误和接口错误；
`tests/test_dashboard_ui.py` 验证共享格式化和空结果行为。

## 演示顺序

当前公共层合并后：

1. 正式模式启动，默认展示 Facebook“数据与计算”：规模、质量 PASS、历史性能；
2. 侧栏切到 LiveJournal，确认节点/边、出入度口径和 PageRank 实验切换；
3. 关闭正式模式，确认五个目标页签以及 A/B/C 的“尚未接入”说明；
4. 合并 A/B/C 模块后，按“网络全景 → 节点与影响力 → 圈层与社区 → 连接与核心结构 →
   数据与计算”顺序演示，并重拍全部截图。

改版前五页签截图保留在 `docs/系统截图/`，仅作历史基线；新截图必须在业务页面模块合并后生成，
不能把旧页面截图冒充改版结果。

当前已通过真实本地 Streamlit 服务实拍两张 D 页面截图：

- `docs/改版截图/01-数据与计算-Facebook.png`
- `docs/改版截图/02-数据与计算-LiveJournal.png`

截图使用 1600px 宽视口，LiveJournal 六项总览指标采用两行三列布局，避免大数字被指标卡截断。
其余八个数据集 × 社交网络业务页截图等待 A/B/C 模块合并后生成。
