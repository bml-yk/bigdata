# B：模块 4 社交关系聚集特征

## 1. 范围

| 数据 | 正式范围 | 图口径 |
|---|---|---|
| Facebook | 全量 4,039 节点、88,234 边 | 无向好友图 |
| LiveJournal | `livejournal_e1` 1% 边抽样：853,397 节点、689,865 条原始有向边 | 互惠/同配使用有向边；三角形/聚类/社区密度使用无向简单投影 |

LiveJournal 样本由仓库既有 Spark 哈希规则固定生成。清理后：

- 删除 5,206 条自环；
- 有向唯一边 684,659 条；
- 无向简单投影 682,014 条。

LiveJournal 的三角形和聚类系数是 **1% 样本无向投影内精确值**，不是 LiveJournal 全图的抽样估计，不能外推到全图。

## 2. 公式与口径

### 三角形与聚类

- 三角形：三个节点两两相连；总数 `sum(triangle_participation) / 3`。
- 局部聚类：

```text
C(v) = 2 * T(v) / (d(v) * (d(v) - 1))
```

- 度小于 2 的节点记为 `0`。
- 平均局部聚类为所有节点的算术平均。
- 全局传递率：

```text
3 * triangle_count / connected_triples
```

### 度数同配性

在每条边两端取度数，计算 Pearson 相关：

- Facebook：无边 `degree(u)` 与 `degree(v)`；
- LiveJournal 主指标：`total_degree = in_degree + out_degree`，比较边两端总度数；
- LiveJournal 补充指标：`out_degree(src)` 与 `in_degree(dst)`。

### 互惠率

仅 LiveJournal 适用，先删除自环与重复有向边：

```text
reciprocity_rate = 存在反向边的有序有向边数 / 全部有序有向边数
pair_share = 互惠无序节点对数 / 唯一无序节点对数
```

### 社区内部密度与跨社区比例

- 无向社区密度分母：`n * (n - 1) / 2`；
- 有向社区密度分母：`n * (n - 1)`；
- 跨社区比例：社区归属不同的边数 / 可确定社区归属的全部边数；
- Facebook 使用 Louvain（`seed=1`，与既有 `facebook_louvain_assignments_summary.json` 同源）；
- LiveJournal 使用 `livejournal_e1` 的 GraphFrames LPA 节点归属
  （`max_iter=10`、`shuffle_partitions=64`）。

### 抽样最短路径

- 从最大连通分量／最大弱连通分量中按固定种子 `20261230` 选 24 个地标；
- 每个地标做一次 BFS；
- 报告“可达节点数 / 全图节点数”；
- 有限路径均值、 中位数和最大值只统计实际可达的非自身节点；
- 不可达节点不记为 0 距离。

## 3. Facebook 全量结果

| 指标 | 结果 |
|---|---:|
| 三角形数量 | 1,612,010 |
| 平均局部聚类 | 0.605547 |
| 全局传递率 | 0.519174 |
| 至少参与一个三角形的节点 | 3,963 / 4,039 |
| 度数同配性 | 0.114743 |
| Louvain 社区数 | 16 |
| 社区内部边 | 84,734 |
| 跨社区边 | 3,500 |
| 跨社区比例 | 3.9667% |
| 社区内部总体密度 | 0.109528 |
| 地标平均可达比例 | 100% |
| 有限路径平均长度 | 3.819455 |
| 最大有限距离 | 8 |

Facebook 好友关系存在明显三人闭合结构：局部聚类平均为 `0.605547`。度数同配性为
`0.114743`，表示高度节点整体上略更倾向连接高度节点，但相关较弱。

## 4. LiveJournal 1% 边抽样结果

| 指标 | 结果 |
|---|---:|
| 样本内三角形（无向投影） | 1,082 |
| 平均局部聚类 | 0.001060 |
| 全局传递率 | 0.002266 |
| 参与三角形的节点 | 3,017 / 853,397 |
| 总度数同配性 | 0.053267 |
| `out(src)` 与 `in(dst)` 同配性 | 0.019657 |
| 去重后有向边 | 684,659 |
| 有反向边的有序边 | 5,290 |
| 互惠节点对 | 2,645 |
| 唯一无序节点对 | 682,014 |
| 互惠率（有序边口径） | 0.7726% |
| 互惠对占比（无序对口径） | 0.3878% |
| LPA 社区数 | 535,279 |
| 单节点社区比例 | 73.1518% |
| 有向社区内部边 | 9,733 |
| 有向跨社区边 | 674,926 |
| 有向跨社区比例 | 98.5784% |
| 无向社区内部边 | 9,703 |
| 无向跨社区边 | 672,311 |
| 无向跨社区比例 | 98.5773% |
| 最大弱连通分量 | 257,979 节点（30.2297%） |
| 地标平均全图可达比例 | 0.7678% |
| 有限路径平均长度 | 20.682964 |
| 最大有限距离 | 74 |

解释限制：

- 1% 边抽样非常稀疏，三角形和聚类远低于 Facebook，只代表该样本；
- LPA 在样本无向投影上高度碎片化，单节点社区占 `73.1518%`，因此跨社区比例接近
  `98.58%` 不能解释成真实用户很少在同一兴趣圈；
- LiveJournal 地标沿关注方向 BFS，平均只能覆盖全图约 `0.77%` 节点；有限路径均值
  `20.68` 只是在可达部分上计算，不能写成全图平均最短距离；
- 聚类系数高只表示邻居之间更容易互连，不代表社区划分稳定。

社区连接的边统计使用公共清理边表：已删除 5,206 条自环，因此有向边分母是
`684,659`。既有 LPA 汇总若以 `689,865` 条原始有向边为分母，会得到
`97.8345%`；模块 4 的 `98.5784%` 与之不是同一边分母，文档和页面不得直接混写。

## 5. 输出文件

```text
results/aggregation/facebook_summary.json
results/aggregation/facebook_clustering_by_degree.csv
results/aggregation/facebook_community_density.csv
results/aggregation/facebook_cross_community_edges.csv
results/aggregation/facebook_path_samples.csv
results/aggregation/livejournal_e1_summary.json
results/aggregation/livejournal_e1_clustering_by_degree.csv
results/aggregation/livejournal_e1_community_density.csv
results/aggregation/livejournal_e1_cross_community_edges.csv
results/aggregation/livejournal_e1_path_samples.csv
```

完整节点级指标只写分析层 Parquet，不提交 Git：

```text
data/parquet/_derived/facebook/ads/aggregation_node_metrics/
data/parquet/_derived/livejournal_e1/ads/aggregation_node_metrics/
```

页面模块为 `src/dashboard_pages/aggregation.py`，已通过 `PAGE_SPECS` 接入
“社交关系聚集特征”，没有修改 `app.py` 或页面注册表。

## 6. 运行与验证

```powershell
.\.venv\Scripts\python.exe src\network_lab\aggregation.py `
  --dataset all --landmark-count 24 --landmark-seed 20261230 --louvain-seed 1

.\.venv\Scripts\python.exe -m pytest tests\test_aggregation.py -q
.\.venv\Scripts\python.exe src\validate_network_results.py
.\.venv\Scripts\python.exe src\check_results.py
```
