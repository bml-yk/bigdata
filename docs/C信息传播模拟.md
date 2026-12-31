# C：模块 3 信息传播模拟

## 一、边界与声明

本模块实现的是 **独立级联传播模拟（Independent Cascade）**。结果是给定图、传播概率、种子集合和随机种子下的合成蒙特卡洛实验，**不是 Facebook 或 LiveJournal 平台上的真实历史转发**。

数据范围固定为：

| tag | 节点 | 边 | 传播方向 |
|---|---:|---:|---|
| `facebook` | 4,039 | 88,234 条无向好友关系 | 无向，每条好友关系双向可传播 |
| `livejournal_e1` | 853,397 | 689,865 条原始有向边；删自环后 684,659 条唯一边 | 有向，只沿 `source -> target` 关注方向传播 |

`livejournal_e1` 是 LiveJournal 的 **1% 边抽样**，所有 LiveJournal 传播结论都限定在该样本上，不能外推为 LiveJournal 全图。

## 二、模型口径

一次独立级联运行遵循以下规则：

1. 五种策略使用相同数量 `K` 的初始种子；
2. 种子记为第 0 轮的已覆盖节点；
3. 每个已激活节点在首次进入传播前沿时，对其每条可传播出边各尝试一次，传播成功概率统一为 `p`；
4. 同一轮中新增激活的节点进入下一轮前沿，不会在当轮继续传播；
5. 达到 `max_rounds`、覆盖全图或某轮没有新增节点时停止；
6. 同一实验内所有策略共用同一个 `p`，不为单个策略单独调参。

Facebook 的每个无向边在模拟中展开成两个方向的弧；LiveJournal 保留原始有向边，反向不存在时不会传播回去。

## 三、五种种子策略

| 策略 | 规则 | 并列规则 |
|---|---|---|
| 度数最高 `degree` | Facebook 使用无向度；LiveJournal 使用有向出度（只有出边能向下游传播） | 节点 ID 升序 |
| PageRank 最高 `pagerank` | 使用 `src/08_pagerank_influence.py` 的节点级 PageRank；Facebook 为无向对称转移，LiveJournal 为有向转移 | 节点 ID 升序 |
| k-core 最高 `kcore` | 使用 B 生成的无向投影 `core_number` 节点级归属 | 节点 ID 升序 |
| 跨社区连接最高 `cross_community` | Facebook 统计跨社区邻居边数（使用全图 Louvain 归属）；LiveJournal 统计指向不同社区的出边数（使用 1% 样本 LPA 归属） | 节点 ID 升序 |
| 随机种子 `random` | 每个重复使用一组新的 `K` 个不重复节点；正式运行 30 次重复即至少 30 组随机种子集合 | 集合内部按节点 ID 排序展示 |

PageRank、k-core 或社区归属缺失时，对应策略不会被度数、随机值或手写值替代；脚本直接报错并提示先运行相应的节点指标脚本。

## 四、复现与共同随机配置

- 基础随机种子：`base_seed=42`；
- 第 `r` 个重复（从 1 开始）使用 `replicate_seed = base_seed + r - 1`；
- 随机数生成器：`numpy.random.Generator(PCG64)`；
- 同一重复内先一次性抽取全部弧的阈值，五种策略共享同一组阈值，减少策略比较中的无关随机波动；
- `repeats >= 3` 强制开启，保证随机策略至少有三组种子集合；正式结果为 30 次重复；
- 每次运行都保存，不只保存均值。

### 正式结果与交互重跑的隔离

- 正式结果只能由 `src/network_lab/propagation.py` 的 `run_propagation` 写入 `results/propagation/`，结果标记为 `run_kind=official`、`official_result=true`；
- 页面上的参数重跑调用 `run_interactive_propagation`，结果只保存在当前浏览器/Streamlit 会话内存中，标记为 `run_kind=interactive`、`official_result=false`、`persistence=session_memory_only`，`files` 为空，不写入或覆盖正式结果文件；
- 页面会明确显示当前展示的是“正式结果（只读）”还是“交互临时结果（不覆盖正式结果）”，并提供“恢复显示正式结果”按钮；
- 正式结果信封的 `parameters`、`input`、`provenance`、`files` 及页面“查看溯源信息”区域记录了输入路径、节点指标来源、参数、随机种子、脚本、生成时间和数据口径；结果 JSON 不写机器绝对路径。

## 五、代码与结果文件

代码：

```text
src/network_lab/framework.py            公共图读取入口 load_graph(directed / undirected_projection) 与结果信封
src/network_lab/propagation.py          独立级联模型、种子选择、实验聚合与结果输出
src/dashboard_pages/propagation.py      C 的传播页面，实现 render(dataset)
tests/test_propagation.py               小图、复现、契约与页面测试
src/validate_network_results.py         已增加 propagation 专项完整性校验
```

所有网络实验模块必须通过 `src/network_lab/framework.py` 的
`load_graph(tag, view="directed" | "undirected_projection", parquet_root=...)` 读取节点和边；
该入口统一处理自环删除、重复边清理、无向投影规范化、输入清理计数和逻辑来源路径。
传播模块中 Facebook 使用 `undirected_projection`，LiveJournal 使用 `directed`；模块 1 领结也已切换到这个公共入口，不能再各自解析 Parquet。

每个数据集的结果位于 `results/propagation/`：

```text
<tag>_summary.json       统一结果信封、参数、汇总、检查与文件清单
<tag>_strategies.csv     五策略最终覆盖、每种子新增覆盖、胜出次数
<tag>_curves.csv         每轮平均覆盖率、平均新增节点和标准差
<tag>_runs.csv           每次重复的最终结果与目标轮次
<tag>_run_curves.csv     每次重复每一轮的实际曲线
<tag>_targets.csv        10% / 20% / 30% 目标轮次及“未达到”状态
<tag>_overlap.csv        五策略最终覆盖集合的 5×5 平均 Jaccard 重叠
<tag>_wins.csv           整体胜出次数（并列时平分胜出次数）
<tag>_seeds.csv          每个策略的种子节点、社区、度数、PageRank、核心数和跨社区分数
```

## 六、正式结果

### 6.1 Facebook 全量无向图

参数：`p=0.05`，`K=20`，`repeats=30`，`max_rounds=30`，`base_seed=42`。

| 策略 | 平均最终覆盖率 | 覆盖率标准差 | 每种子新增覆盖 | 胜出次数 |
|---|---:|---:|---:|---:|
| PageRank 最高 | **55.53%** | 0.79 个百分点 | **111.14** | **26 / 30** |
| 度数最高 | 53.53% | 0.77 个百分点 | 107.10 | 0 / 30 |
| 随机种子 | 52.22% | 3.72 个百分点 | 104.47 | 4 / 30 |
| 跨社区连接最高 | 51.40% | 2.87 个百分点 | 102.81 | 0 / 30 |
| k-core 最高 | 44.51% | 11.07 个百分点 | 88.88 | 0 / 30 |

主要观察：

- PageRank 种子取得最高平均最终覆盖，并在 30 次重复中胜出 26 次；
- PageRank 与度数种子有 7 / 20 个节点重合，最终覆盖集合平均 Jaccard 为 **0.964**，说明两者结果接近但并非完全相同；
- k-core 最高策略的平均覆盖最低且波动最大（标准差约 11.07 个百分点）；
- 10% / 20% / 30% 目标覆盖率在大多数策略的全部重复中均可达到，k-core 策略有 27 / 30 次达到 20% 与 30%。

### 6.2 LiveJournal 1% 边抽样有向图

参数：`p=0.10`，`K=20`，`repeats=30`，`max_rounds=30`，`base_seed=42`。

| 策略 | 平均最终覆盖率 | 平均覆盖节点 | 每种子新增覆盖 | 胜出次数 |
|---|---:|---:|---:|---:|
| 度数最高 | **0.0176%** | **150.1** | **6.505** | **15 / 30（并列）** |
| 跨社区连接最高 | **0.0176%** | **150.1** | **6.505** | **15 / 30（并列）** |
| k-core 最高 | 0.0042% | 36.2 | 0.808 | 0 / 30 |
| PageRank 最高 | 0.0032% | 27.3 | 0.367 | 0 / 30 |
| 随机种子 | 0.0025% | 21.7 | 0.087 | 0 / 30 |

主要观察：

- 在 1% 边抽样上，全网平均出度只有 0.808，图非常稀疏；在 `p=0.10` 下所有策略绝对覆盖都很低；
- 度数最高与跨社区连接最高在 30 / 30 次重复中并列覆盖最高（各分得 15 次胜出）；
- 在正式 LPA 划分中 535,279 个社区高度碎片化、97.8% 的有向边跨社区，因此“跨社区出边数”与出度选出的种子集合在当前样本中完全相同。这是社区划分口径导致的真实结果，不是代码复制；
- 10% / 20% / 30% 目标覆盖率均未达到，`targets.csv` 明确写为 `not_reached`，页面显示“未达到”；
- 该结果只说明 1% 边抽样与该 `p` 下的传播能力，不能外推为 LiveJournal 全图传播规模。

## 七、复现命令

先准备节点级分析层资产（默认路径 `data/parquet/`，派生 Parquet 不提交 Git）：

```powershell
.\.venv\Scripts\python.exe .\src\08_pagerank_influence.py --dataset all --livejournal-source parquet
.\.venv\Scripts\python.exe .\src\04_community.py --task lpa --dataset livejournal_e1 --max-iter 10 --partitions 64
.\.venv\Scripts\python.exe .\src\07_community_core_assets.py --part core
.\.venv\Scripts\python.exe .\src\07_community_core_assets.py --part facebook
```

运行正式传播实验：

```powershell
.\.venv\Scripts\python.exe .\src\network_lab\propagation.py --dataset facebook --probability 0.05 --seed-count 20 --repeats 30 --max-rounds 30 --seed 42
.\.venv\Scripts\python.exe .\src\network_lab\propagation.py --dataset livejournal_e1 --probability 0.10 --seed-count 20 --repeats 30 --max-rounds 30 --seed 42
```

如果 Parquet 输入位于其他目录，可使用 `--data-root <data/parquet>`；需要把输入与节点级派生资产分开存放时，再使用 `--assets-root`。结果中只写机器无关的逻辑路径。

大屏页面的按需重跑默认读取 `framework.PARQUET_ROOT`；如数据在外部目录，可设置环境变量 `BIGDATA_PROPAGATION_DATA_ROOT`（可选 `BIGDATA_PROPAGATION_ASSETS_ROOT` 单独指向分析层）。交互重跑只保存在会话内存中，不写正式结果；正式结果仍由上面的命令行写入 `results/propagation/`。

测试与校验：

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_propagation.py -q
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m compileall -q app.py src tests
.\.venv\Scripts\python.exe .\src\validate_network_results.py
```


## 八、已知限制

1. 这是合成独立级联模拟，不代表真实历史传播、转发时间线或未来关系；
2. 阈值模型、真实事件时间和帖子内容均不在本模块第一阶段范围内；
3. LiveJournal 结果只适用于 `livejournal_e1` 1% 边抽样，不能外推为全图；
4. 跨社区策略依赖当前 Louvain/LPA 社区划分；社区划分改变时种子集合会改变；
5. 页面按需重跑要求本机存在完整 Parquet 输入和 PageRank、k-core、社区归属资产；缺少时明确失败，不生成占位或随机曲线，也不会覆盖正式结果；
6. 交互临时结果只保存在当前页面会话，刷新或切换后需重新运行，正式结论只引用 `results/propagation/` 中已提交且通过校验的 official 结果。

## 九、交接给 6 号和 7 号

传给 6 号/大屏的内容：

```text
src/dashboard_pages/propagation.py
results/propagation/facebook_summary.json
results/propagation/livejournal_e1_summary.json
results/propagation/facebook_curves.csv
results/propagation/livejournal_e1_curves.csv
results/propagation/facebook_overlap.csv
results/propagation/livejournal_e1_overlap.csv
results/propagation/*_strategies.csv
results/propagation/*_targets.csv
results/propagation/*_seeds.csv
```

传给 7 号的关键数字：

```text
Facebook（p=0.05, K=20, 30 次重复）：
PageRank 最终覆盖 55.53%，胜出 26/30；度数 53.53%；随机 52.22%；跨社区 51.40%；k-core 44.51%
LiveJournal 1% 边抽样（p=0.10, K=20, 30 次重复）：
度数最高/跨社区最高 0.0176%，并列最高 30/30；k-core 0.0042%；PageRank 0.0032%；随机 0.0025%
10%/20%/30% 目标覆盖率在 LiveJournal 1% 样本上均未达到
```
