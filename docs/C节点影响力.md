# C：节点影响力与大屏页面

## 范围与边界

C 负责节点级 PageRank、重点节点选择、度数/PageRank 对比和“节点与影响力”页。

- C 不直接修改 `app.py`、公共导航或共享样式；
- C 不直接写 `results/graph_views/`，图视图只由 A 的生成器维护；
- C 不重算或改写 B 的 k-core，只读取 A 已合并的 `core_number`；
- 缺失 PageRank 时页面不拿度数代替；缺失节点级 core 时显示“暂无结果”，不写成 core=0。

## PageRank 口径

实现位于 `src/08_pagerank_influence.py`，采用确定性的标准幂迭代：

- 阻尼系数 `damping_factor=0.85`，重置概率 `reset_probability=0.15`；
- 最大迭代 100，收敛阈值 `1e-10`，记录实际迭代数和最终 L1 变化量；
- 自环删除、邻接去重；悬挂节点质量按均匀分布分摊到全部节点；
- 最终得分归一化为总和 1，不把易失效的名次写入 Parquet；
- 输出只含 `node_id:int64` 与 `score:double`，两列均非空。

### 当前两个输入范围

| 数据集/tag | 使用的图 | PageRank 方向口径 | 可解释范围 |
|---|---|---|---|
| `facebook` / `facebook` | 全量 4,039 节点、88,234 条无向边 | 每条无向边对称转移 | Facebook 全图当前参数下的相对中心性 |
| `livejournal` / `livejournal_e1` | 当前为 A 公开的 220 节点 / 220 条有向边局部视图；它源于 `livejournal_e1` 的 1% 边抽样并经视觉裁剪 | 沿 `source→target` 关注方向传播，反向边仅在原图存在时保留 | **仅当前局部视图内排序**，不代表 1% 全样本或 LiveJournal 全图 |

LiveJournal 脚本优先使用 `data/parquet/livejournal_e1/edges` 的 1% DWD 边表；
当本机没有这份 Parquet 时，才回退到 A 的公开局部图视图，并在汇总 JSON 中写入
`input_kind=a_public_local_view`、`visual_sample=true` 和限定说明。

## 分析层输出

完整节点得分写入已忽略的 Parquet：

```text
data/parquet/facebook/ads/pagerank_scores/part-00000.parquet
data/parquet/livejournal_e1/ads/pagerank_scores/part-00000.parquet
```

随仓库提交的紧凑结果为：

```text
results/facebook_pagerank_summary.json
results/facebook_pagerank_top20.csv
results/livejournal_e1_pagerank_summary.json
results/livejournal_e1_pagerank_top20.csv
```

汇总写明 input path、算法、方向口径、数据范围、阻尼/迭代/容差、悬挂节点策略、
归一化、分数总和/最小/最大/均值、实际耗时和已知限制。

运行：

```powershell
.\.venv\Scripts\python.exe .\src\08_pagerank_influence.py --dataset all
.\.venv\Scripts\python.exe .\src\08_pagerank_influence.py --dataset facebook
.\.venv\Scripts\python.exe .\src\08_pagerank_influence.py --dataset livejournal
```

## 接入 A 的图视图

C 不直接改图视图 JSON。先由 C 脚本写出得分，再运行 A 的生成器：

```powershell
.\.venv\Scripts\python.exe .\src\build_graph_views.py --dataset facebook
.\.venv\Scripts\python.exe .\src\build_graph_views.py --dataset livejournal
.\.venv\Scripts\python.exe .\src\validate_graph_views.py
```

A 的 `_optional_numeric_map` 会自动读取 `score` 并写入节点 `attributes.pagerank`。
如果 Parquet 不存在，图视图不伪造分数；缺少 `pagerank` 的视图不会被 C 页面用于展示。

## “节点与影响力”页

模块：`src/dashboard_pages/influence.py`，接口 `render(dataset)`，由 D 的注册表自动接入。

页面只读 `results/` 中的 PageRank 汇总和 A 的图视图：

1. 顶部显示当前 PageRank 的节点/边范围、最高得分、最高得分节点、实际迭代和算法参数；
2. 选择 A 的展示视图，按 PageRank 或度数选重点节点；
3. 使用 A 的复用网络组件与离线坐标，显示所选节点的**一跳邻居图**；不重新运行布局；
4. 显示所选节点 PageRank、当前视图内排名、视图内关系度数和 `core_number`；
5. 在当前视图内绘制“度数 vs PageRank”散点对比，并列出按 PageRank 排序的指标表；
6. 明确说明度数只数直接连接，PageRank 还考虑邻居质量和有向传播，排名仅是当前范围/参数下的相对排序。

Facebook 的度数标为“无向度”；LiveJournal 的局部图分别显示视图内入度、出度。
如果 A 的图视图没有并入 B 的 `core_number`，页面显示“暂无结果”，不会填 0 或模拟值。

## 测试与已知限制

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_influence_pagerank.py tests\test_influence_page.py -q
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe .\src\validate_graph_views.py
.\.venv\Scripts\python.exe .\src\check_results.py
```

已知限制：

- 本机缺少 `livejournal_e1` 的 DWD Parquet，当前 LiveJournal PageRank 仅覆盖公开局部视图；
  不能把其结果写成 1% 全样本或全图排名；
- 当前检入的图视图尚未带入 B 的节点级 `core_number`，因此真实页面中的 k-core 指标会显示“暂无结果”；
  等 A 在具备 B 分析层 Parquet 的环境重生成图视图后会自动出现，不需要修改 C 页面。
