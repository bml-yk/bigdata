# Bigdata — 社交网络结构分析（选题 7）

用 SNAP 的两个真实社交图数据集，在 Spark 上完成结构画像、社区检测与算法验证。
目标不是"跑通算法"，而是给出**能被数据验证的具体结论**。

## 数据集

| 数据集 | 规模 | 用途 |
|---|---|---|
| soc-LiveJournal1 | 约 485 万节点 / 6899 万有向边 | 大规模分析、规模-性能实验 |
| ego-Facebook | 4,039 节点 / 88,234 边，10 个 ego 网络 | 社区检测验证（自带人工圈子做 ground truth） |

数据文件不放进版本库，放 `data/raw/`，下载地址见 `docs/数据说明.md`。

## 目录结构

```
src/            分析脚本，编号即执行顺序
src/network_lab/ 模块 1—7 的统一实验框架与网络实验实现
docs/           上手清单、环境安装、数据说明、分工排期、输出规范、结论台账、报告大纲
data/raw/       原始数据（不进版本库）
data/parquet/   清洗后的中间数据（不进版本库）
results/        指标结果 CSV / JSON（进版本库，大家看同一份数）
figures/        图表输出
lib/            graphframes jar（随仓库分发）
vendor/         graphframes 的 Python 包（随仓库分发）
```

## 快速开始

前提：装好 JDK 17 和 Python 3.11，详见 `docs/上手清单.md`（一页纸，照着做两小时能跑通）和 `docs/环境安装.md`（报错排查）。

```powershell
# 1. 建虚拟环境（只需一次）
python -m venv .venv

# 2. 装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 环境自检，必须跑出「通过 5 / 5」
.venv\Scripts\python.exe src\00_smoke_test.py

# 4. 下数据（先只下 facebook，约 1MB）
.venv\Scripts\python.exe src\download_data.py --dataset facebook

# 5. 清洗并体检
.venv\Scripts\python.exe src\01_load.py --dataset facebook
```

## 数字大屏

大屏入口为 `app.py`，统一由 `src/dashboard_data.py` 读取 `results/` 中其他成员生成的结果，不生成模拟数据；默认开启“正式展示模式”隐藏缺失模块，关闭后对应区域显示“暂无结果”并标注缺失文件。

### 一键启动

Windows 下直接双击根目录的 `start_dashboard.bat`，或在 PowerShell 中执行：

```powershell
.\start_dashboard.bat
```

脚本会自动完成：

1. 检查 `.venv`，不存在时使用 Python 3.11 创建；
2. 缺少大屏依赖或 `requirements.txt` 更新时自动安装；
3. 检查端口占用，`8501` 被占用时自动使用后续空闲端口；
4. 启动 Streamlit 并在浏览器打开大屏。

常用参数：

```powershell
# 指定起始端口
powershell -ExecutionPolicy Bypass -File .\start_dashboard.ps1 -Port 8502

# 启动但不自动打开浏览器
powershell -ExecutionPolicy Bypass -File .\start_dashboard.ps1 -NoBrowser

# 只检查环境和依赖，不启动服务
powershell -ExecutionPolicy Bypass -File .\start_dashboard.ps1 -CheckOnly
```

也可以手动启动：

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

IntelliJ IDEA 用户可以直接使用项目自带的 `Start Dashboard` 运行配置：在顶部运行配置下拉框中选择 `Start Dashboard`，然后点击绿色运行按钮即可。

浏览器打开 <http://localhost:8501>，侧栏可切换 Facebook 和 LiveJournal。大屏公共层按 D 的改版契约组织：

| 页面 | 负责人 | 模块 | 当前接入方式 |
|---|---|---|---|
| 网络全景 | A | `src/dashboard_pages/overview.py` | 已实现：真实网络视图、图例与口径、全局指标解释 |
| 有向领结结构 | 组长 | `src/dashboard_pages/bowtie.py` | 已实现：LiveJournal 1% 边抽样领结、区域规模、互惠率与跨区域有向连接 |
| 信息传播模拟 | C | `src/dashboard_pages/propagation.py` | 已实现：五策略独立级联模拟、传播曲线、目标轮次、种子效率、覆盖重叠和种子明细 |
| 社交关系聚集特征 | B | `src/dashboard_pages/aggregation.py` | 已实现：三角形、聚类、同配、互惠、社区密度、跨社区比例和固定地标路径 |
| 节点与影响力 | C | `src/dashboard_pages/influence.py` | 已实现：重点节点一跳邻居图、度数/PageRank 对比、参数与范围标签 |
| 圈层与社区 | B | `src/dashboard_pages/community.py` | 已实现：Louvain/LPA 社区对比、覆盖范围与结构指标 |
| 连接与核心结构 | B | `src/dashboard_pages/core.py` | 已实现：连通分量、k-core 与全量/抽样口径 |
| Spark 优化实验室 | D | `src/dashboard_pages/spark_lab.py` | 已实现：七因素受控矩阵、Event Log 证据、失败/超时与解释 |
| 数据与计算 | D | `src/dashboard_pages/data_ops.py` | 已实现：范围、质量、运行状态、规模性能 |

`app.py` 只负责页面配置、侧栏、全局样式和页面注册；`src/dashboard_ui.py` 统一空结果、数字格式、范围标签、来源说明和错误提示；`src/dashboard_pages/__init__.py` 保持官方页面顺序并区分“模块尚未合并”和“模块依赖/接口错误”。正式展示模式只显示已接入或需要报错的页面；关闭后会列出未接入模块及“暂无结果”的缺失来源。

“数据与计算”页当前读取：

- 数据范围与状态：`results/<dataset>_warehouse_summary.json`、`results/<dataset>_summary.json`；
- 质量门禁：`results/final_acceptance.json`；
- 历史规模曲线：`results/<dataset>_scale_localall.csv`；
- LiveJournal PageRank 实验：`results/livejournal_pagerank_scale_summary.json` 及对应规模、并行度、shuffle CSV。

“节点与影响力”页当前读取：

- C 的正式汇总：`results/facebook_pagerank_summary.json`、`results/livejournal_e1_pagerank_summary.json`；
- A 的图视图：`results/graph_views/<dataset>/manifest.json` 及节点的 `attributes.pagerank`；
- k-core：图视图合并后的节点 `attributes.core_number`；未提供时显示“暂无结果”。

PageRank 的节点级 Parquet 位于 `data/parquet/<tag>/ads/pagerank_scores/`，不提交到 Git。
LiveJournal 正式 PageRank 使用完整 1% 边抽样 DWD（853,397 节点、689,865 条原始边、
684,659 条去重边，107 轮收敛，Top1 为节点 96832）；A 的 220 节点图是展示子集，
页面会区分全范围统计与视图内排名，详见 `docs/C节点影响力.md`。

“社交关系聚集特征”页当前读取：

- 正式汇总：`results/aggregation/facebook_summary.json`、
  `results/aggregation/livejournal_e1_summary.json`；
- 社区密度、跨社区边、按度数聚类和地标路径明细：`results/aggregation/*_*.csv`；
- Facebook 为全量精确指标；LiveJournal 只使用 `livejournal_e1` 1% 边抽样，
  三角形与聚类是样本无向投影内精确值，不外推全图。

“信息传播模拟”页当前读取：

- 正式汇总：`results/propagation/<tag>_summary.json`；
- 明细与图表：`results/propagation/<tag>_*.csv`（策略汇总、传播曲线、每次运行、目标轮次、Jaccard 重叠、胜出次数、种子明细）；
- 页面明确标注“独立级联传播模拟”，不表示平台真实历史转发；
- 页面交互重跑只在会话内存中计算并标记为 `run_kind=interactive` / `official_result=false`，不写入或覆盖 `results/propagation/` 正式结果；页面可展开查看参数、输入来源和生成时间等溯源信息；
- 正式结果为 Facebook `p=0.05` 与 LiveJournal 1% 边抽样 `p=0.10`，每个数据集内五种策略共用同一 `p`，`K=20`、30 次重复、最大 30 轮、基础种子 42。

“Spark 优化实验室”页读取 `results/spark_lab/facebook_summary.json`、`facebook_runs.csv`、
`facebook_aggregates.csv` 和 `facebook_comparisons.csv`。正式实验包含 7 个因素组、16 个配置，
每档预热 1 次并正式运行 3 次；图基准的业务输入/输出签名一致，合成倾斜组最终输出一致。
Event Log 的 Shuffle、Spill、GC、任务分位数和最慢阶段均有逐次证据；详见
`docs/DSpark优化实验室.md`。

口径说明：

- Facebook 使用无向度；LiveJournal 区分入度、出度，平均入度与最大出入度不从无向字段借用。
- 全量、1% 边抽样、物理分片抽样的标签统一由 `src/dashboard_data.py` 生成，页面不手工改写。
- 缺少或损坏的结果在正式展示模式隐藏，在调试模式显示“暂无结果”和缺失来源；A/B/C 文件尚未合并时显示“尚未接入”，不使用模拟内容填充。
- 新版 D 页面实拍截图位于 `docs/改版截图/`，覆盖 Facebook、LiveJournal 两个“数据与计算”页；
  `docs/系统截图/` 中十张图片保留为改版前五页签基线。A/B/C 四个社交网络页合并后，再按
  `docs/D公共框架与验收.md` 的演示顺序统一重拍整套截图。图表复核清单见 `docs/图表清单.md`。

**注意**：不要自己写 `SparkSession.builder`，统一用 `src/spark_session.py` 里的 `get_spark()`。
Windows 上 Spark 的三个坑（winutils、worker 解释器、checkpoint）都在那里处理好了。

## 脚本清单

| 脚本 | 作用 | 状态 |
|---|---|---|
| `download_data.py` | 从 SNAP 下载数据集，支持断点续传 | 已跑通 |
| `00_smoke_test.py` | 环境体检 | 已跑通 5/5 |
| `01_load.py` | 清洗边表、抽样、存 parquet、输出体检报告 | 已跑通（facebook 全量 / livejournal 全量与 1% 抽样） |
| `02_degree.py` | 度分布、Top 节点、头部占比、幂律拟合 | 已跑通（facebook / livejournal 全量） |
| `03_components.py` | 弱连通（Spark）+ 强连通与 k-core（networkx） | 已跑通（facebook 全量 / livejournal_e1 1%） |
| `04_community.py` | Louvain + 人工圈子 NMI / LPA 稳定性 | 已跑通（facebook / livejournal_e1） |
| `05_scale_test.py` | PageRank 规模、并行度与 shuffle 调参 | 已跑通（livejournal，3 次重复） |
| `06_rdd_topn.py` | RDD 与 DataFrame 双实现 Facebook 无向度 Top10 | 已跑通并一致 |
| `validate_components.py` | 连通性/k-core 结果独立校验 | 已跑通 |
| `validate_community.py` | 社区覆盖度与稳定性结果独立校验 | 已跑通 |
| `check_data.py` | 数据一致性检查 | 已跑通 |
| `check_results.py` | 全项目结果一键验收（16 项，失败返回非零） | 16/16 PASS |
| `warehouse.py` | 把 DWD parquet 汇总成 ADS 层 | 已跑通（facebook / livejournal） |
| `run_pipeline.py` | 数据清洗和 ADS 汇总的统一入口 | 已跑通（facebook），LiveJournal 支持 `--skip-load` |
| `build_graph_views.py` | 生成版本化网络图视图、离线布局与 manifest | 已跑通（Facebook / LiveJournal） |
| `validate_graph_views.py` | 校验图视图 Schema、路径、节点、边与分组一致性 | 已跑通 |
| `src/network_lab/bowtie.py` | 计算 LiveJournal 有向领结、区域统计、跨区域流向和节点归属 | 已跑通 `livejournal_e1` |
| `src/network_lab/propagation.py` | 模块 3 独立级联模拟、五类种子、Jaccard 重叠与完整结果输出 | 已跑通 `facebook` / `livejournal_e1` |
| `src/dashboard_pages/propagation.py` | 模块 3 大屏页面：传播曲线、最终覆盖、目标轮次、种子效率、重叠热图与重跑器 | 已实现 |
| `src/network_lab/link_prediction.py` | 模块 5 拓扑留出关系预测：3 组独立划分、随机/困难负样本、五算法、AUC/P@K/Recall@K、PPR 收敛诊断与解释 | 已跑通 `facebook` / `livejournal_e1` |
| `src/dashboard_pages/link_prediction.py` | 模块 5 页面：候选范围、评测表、分数分布和可解释推荐示例 | 已实现 |
| `src/network_lab/spark_experiments.py` | 模块 6 七因素受控 Spark 矩阵、Event Log 解析与正式结果 | 已跑通，16 配置 ×（1 预热 + 3 正式） |
| `src/dashboard_pages/spark_lab.py` | 模块 6 实验室页面：配置对比、Shuffle/Spill/GC、任务分位数和原因解释 | 已实现 |
| `src/network_lab/aggregation.py` | 模块 4 三角形、聚类、同配、互惠、社区密度/跨社区边和固定地标路径 | 已跑通 `facebook` / `livejournal_e1` |
| `src/dashboard_pages/aggregation.py` | 模块 4 大屏页面：指标解释、公式、范围、社区密度和路径抽样图 | 已实现 |
| `validate_network_results.py` | 校验模块 1—7 的统一结果信封及已实现模块的完整性 | 已跑通 |

公共模块：

| 文件 | 作用 |
|---|---|
| `common.py` | 路径、读写、数据集校验基准 |
| `plot_style.py` | 中文字体、统一配色、300dpi 出图 |

## 文档索引

| 文档 | 什么时候看 |
|---|---|
| `docs/上手清单.md` | **新人从第一步开始看这个** |
| `docs/环境安装.md` | 装环境、排查报错 |
| `docs/数据说明.md` | 数据长什么样、校验点 |
| `docs/分工与排期.md` | 认领任务、看时间节点 |
| `docs/输出规范.md` | 产出文件怎么命名、怎么写 |
| `docs/图表清单.md` | 12 张正式图表的清单、口径与视觉复核结果 |
| `docs/结论台账.md` | 写报告时抄数字 |
| `docs/报告大纲.md` | 写哪一章、写多少字 |
| `docs/RDD与结果验收.md` | RDD Top10、双实现对照和技术说明 |
| `docs/最终验收报告.md` | 7号交给1号的关键数字与未解决项 |
| `docs/D公共框架与验收.md` | D 的公共导航、页面注册、数据与计算、截图和演示顺序 |
| `docs/DSpark优化实验室.md` | 模块 6 的七因素矩阵、Event Log 口径、正式结果、复现命令与限制 |
| `docs/C信息传播模拟.md` | 模块 3 独立级联传播的参数口径、正式结果、复现命令与限制 |
| `docs/A图视图与网络全景.md` | A 的图视图规则、生成命令、当前网络资产与页面边界 |
| `docs/社交网络大屏改版操作手册.md` | 四人改版的统一口径、公共契约、职责边界与验收规则 |
| `docs/七人并行开发操作手册.md` | 下一阶段模块 1—7 的七人分工、并行顺序、AI 协作规则、实现步骤和验收门禁 |
| `docs/F链路预测实验.md` | 模块 5 的留出验证、五算法口径、真实结果、复现命令与限制 |

## 当前进度

- [x] 环境底座（Spark 3.5.1 + GraphFrames 0.8.3）跑通，本机 5/5
- [x] 数据下载与清洗：Facebook 全量（4,039 / 88,234）、LiveJournal 全量（4,847,571 / 68,993,773）
- [x] Facebook / LiveJournal 度分布、Top 节点、头部占比与幂律拟合
- [x] 连通性、强连通与 k-core（Facebook 全量；LiveJournal 全量弱连通 + 1% 边抽样强连通/k-core）
- [x] 社区检测：Facebook 人工圈子 NMI 与 10 种子 Louvain 稳定性；LiveJournal 1% LPA 确定性复现
- [x] PageRank 规模、并行度与 shuffle 调参实验（每档 3 次重复）
- [x] RDD / DataFrame Top10 对照，节点、度数和排序完全一致
- [x] 旧版五页签数字大屏作为历史基线完成，双数据集 + 口径标签 + 来源标注 + 10 张截图
- [x] D 公共框架改版：模块化入口、页面注册表、共享样式、空结果/错误提示与“数据与计算”页
- [x] A 网络全景：版本化图视图、离线布局、契约校验、可复用图组件与 10 个 Facebook ego + LiveJournal 局部网络
- [x] 图表清单与视觉复核（`docs/图表清单.md`，12 张图）
- [x] 全项目结果验收 16/16 PASS，pytest 全部通过
- [x] 模块 1 有向领结：统一实验框架、真实 `livejournal_e1` 结果和领结大屏已接入
- [x] 模块 3 信息传播模拟：五策略独立级联、30 次可复现实验、结果文件和传播大屏已接入
- [x] 模块 5 链路预测：五算法共享训练图与候选集，双数据集真实结果、无泄漏测试、解释页面已接入
- [x] 模块 6 Spark 优化实验室：7 因素 16 配置、48 次正式运行 + 16 次预热、Event Log 证据与页面
- [ ] A/B/C 四个社交网络页面模块合并后，重拍新版五页签截图并完成整体验收
- [ ] 正式报告与答辩材料（本轮不做）
- [ ] Issue #7 亮点实验：本轮明确暂缓，不进入验收

## 协作约定

1. 任务在 GitHub **Issues** 里认领（7 条，见 `docs/分工与排期.md` 第三节）。
2. 每人一个分支，合并前开 PR，由技术负责人 review。
3. 提交信息写"做了什么"，不写"update"。
4. `data/` 和 `.venv/` 不进版本库，`.gitignore` 已配好。
5. 指标结果统一写进 `results/`，文件名带数据集前缀。

环境问题先查 `docs/环境安装.md` 的报错对照表，查不到再发群里。
