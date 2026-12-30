# A：图视图与网络全景

## 范围与边界

A 只维护版本化图视图、离线布局、`manifest.json`、可复用网络图组件和“网络全景”页。
A 不计算或改写 Louvain、LPA、k-core、PageRank 等算法结果。

当前交付不依赖尚未合并的 B/C 页面，使用仓库已经存在的原始图和 DWD：

- Facebook：原始 ego 边与 `circle*` 人工圈子标注；
- LiveJournal：`data/parquet/livejournal_e1/edges` 的 1% 边抽样。

生成器会探测 B/C 按公共契约写入的分析层 Parquet。文件存在时自动补充节点归属和属性：

```text
data/parquet/<tag>/ads/community_assignments/algorithm=louvain_ego
data/parquet/<tag>/ads/community_assignments/algorithm=lpa
data/parquet/<tag>/ads/core_assignments
data/parquet/<tag>/ads/pagerank_scores
```

文件不存在时对应字段直接省略，不生成模拟值。B/C 合并后重新运行生成器即可把分析结果接入网络图。

## 当前图视图

### Facebook

`results/graph_views/facebook/` 包含 10 个 ego 视图，默认展示 ego 698：

- ego 698 完整保留 61 个节点、270 条边，`visual_sample=false`；
- 人工圈子按 egos 隔离，保留完整多归属数组；
- 超过 220 节点或 1,500 边的 ego 视图，从 ego 节点按邻居度数稳定扩展，保证连通和上限；
- 所有视觉裁剪视图明确标记 `visual_sample=true`。

### LiveJournal

`results/graph_views/livejournal/local/hub_neighborhood.json` 是当前独立视图：

- 范围固定为 `livejournal_e1` 的 1% 边抽样；
- 在最大弱连通分量内，以抽样关系度数最高的节点 10009 为焦点；
- 按邻居度数降序做确定性连通扩展，当前为 220 个节点、220 条有向边；
- 保留原始关注方向、入度、出度；未计算的社区、核心数或 PageRank 属性直接省略，不填模拟值；
- 该图是视觉裁剪后的结构视图，不用于覆盖全量节点数、弱连通或 PageRank 指标。

等节点级社区归属可用后，可以再生成社区元网络。元网络必须同时考虑社区规模和跨社区连接数，
不能把数十万个碎片化社区全部放进浏览器。

## 生成与校验

生成两个数据集的全部视图：

```powershell
.\.venv\Scripts\python.exe src\build_graph_views.py --dataset all
.\.venv\Scripts\python.exe src\validate_graph_views.py
```

单独生成：

```powershell
.\.venv\Scripts\python.exe src\build_graph_views.py --dataset facebook
.\.venv\Scripts\python.exe src\build_graph_views.py --dataset livejournal
```

默认使用 `seed=42`、220 节点、1,500 边和 12 次 spring layout 迭代。相同输入与参数应产生相同 JSON。

校验器执行两层检查：

1. 两个公开 JSON Schema；
2. Schema 无法表达的语义，包括节点 ID 唯一、边端点存在、有向/无向边去重、自环、坐标有限、
   membership 引用存在、group size 与视图内节点一致、manifest 路径不越界、登记数量与实际一致。

任一检查失败时返回非零退出码。

## 页面与复用组件

- `src/dashboard_pages/overview.py`：实现 D 注册表要求的 `render(dataset)`；
- `src/dashboard_graph.py`：读取 manifest/view并绘制网络图，供后续页面复用；
- 页面只通过 D 的公共页面注册接入，不修改 `app.py`；
- 全局指标读取正式结果，网络区域只展示当前视图，并分别标注全量、1% 抽样和视觉裁剪。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_graph_views.py tests\test_dashboard_graph.py tests\test_overview_page.py -q
.\.venv\Scripts\python.exe -m pytest tests -q
```

测试覆盖确定性选择、连通裁剪、圈子多归属、路径越界、悬空边、坐标、箭头、双数据集页面和 D 公共入口。
