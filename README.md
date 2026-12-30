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

浏览器打开 <http://localhost:8501>，侧栏可切换 Facebook 和 LiveJournal。五个标签页与结果文件对应如下：

| 页面 | 结果文件 |
|---|---|
| 总览 | `results/<dataset>_warehouse_summary.json`、`results/<dataset>_summary.json`（LiveJournal 有向图的最大出度/最大入度/平均出度取后者） |
| 度分布与 Top10 | Facebook：`facebook_degree_summary.json`、`facebook_degree_dist.csv`、`facebook_top20.csv`；LiveJournal：`livejournal_degree_summary.json`、`livejournal_degree_dist_in.csv`、`livejournal_degree_dist_out.csv`、`livejournal_top20.csv` |
| 连通性 | Facebook：`facebook_components_summary.json`、`facebook_kcore_summary.json`；LiveJournal：`livejournal_components_summary.json`（全量弱连通）+ `livejournal_e1_components_summary.json`、`livejournal_e1_kcore_summary.json`（1% 边抽样强连通/k-core） |
| 社区检测 | Facebook：`facebook_community_summary.json`、`facebook_circles_summary.json`、`facebook_circles_nmi.csv`、`facebook_louvain_stability.csv`、`facebook_stability_pairwise_nmi.csv`；LiveJournal：`livejournal_e1_lpa_summary.json`、`livejournal_e1_lpa_diagnostics.json`、`livejournal_e1_lpa_stability.csv`、`livejournal_e1_lpa_pairwise_nmi.csv`（均为 1% 边抽样、无向简单投影） |
| 规模性能 | 历史基础作业对照：`results/<dataset>_scale_localall.csv`；LiveJournal 正式 PageRank 实验：`livejournal_pagerank_scale_summary.json` 与 `livejournal_pagerank_scale_local1/local4/localall.csv`、`livejournal_pagerank_parallel.csv`、`livejournal_pagerank_shuffle.csv` |

口径说明：

- 总览的最大度、平均度取自 `<dataset>_warehouse_summary.json`；度分布页的分位数统一取自 `<dataset>_degree_summary.json`（LiveJournal 为入度/出度分别统计的正式结果）。Facebook 两份文件存在 1 的差异（warehouse：P90=112、P99=199；degree_summary：P90=113、P99=200），大屏按页面标注来源分别展示，不做人工改写；LiveJournal 的 `warehouse_summary.degree_quantiles.p999=20293` 只统计有出度节点，正式分位数以 `degree_summary.json`（出度 P99.9=401、入度 P99.9=435）为准。
- 度分布页的 Tab 名称沿用任务书的「度分布与 Top10」，表格实际展示 Top20（任务书第三部分要求 Top20）。
- LiveJournal 总览按有向图展示最大出度、最大入度与平均出度；Facebook 继续使用无向 `degree`。
- LiveJournal 的强连通、k-core 与 LPA 社区结果来自 `livejournal_e1`（1% 边抽样），页面均显式标注“1% 边抽样”，不与全量弱连通或 PageRank 的物理分片口径混写；PageRank 规模曲线为 5%–100% 物理哈希分片抽样，100% 档即全量。
- 侧栏「正式展示模式」默认开启，缺少结果的模块直接隐藏；关闭后可查看“暂无结果”占位与缺失文件来源。

十张运行截图保存在 `docs/系统截图/`，覆盖两个数据集的五个页面；LiveJournal 度分布页已接入正式入度/出度结果，社区页与性能页分别展示 1% LPA 稳定性和 PageRank 实验。图表复核清单见 `docs/图表清单.md`。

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

## 当前进度

- [x] 环境底座（Spark 3.5.1 + GraphFrames 0.8.3）跑通，本机 5/5
- [x] 数据下载与清洗：Facebook 全量（4,039 / 88,234）、LiveJournal 全量（4,847,571 / 68,993,773）
- [x] Facebook / LiveJournal 度分布、Top 节点、头部占比与幂律拟合
- [x] 连通性、强连通与 k-core（Facebook 全量；LiveJournal 全量弱连通 + 1% 边抽样强连通/k-core）
- [x] 社区检测：Facebook 人工圈子 NMI 与 10 种子 Louvain 稳定性；LiveJournal 1% LPA 确定性复现
- [x] PageRank 规模、并行度与 shuffle 调参实验（每档 3 次重复）
- [x] RDD / DataFrame Top10 对照，节点、度数和排序完全一致
- [x] 数字大屏接入全部正式结果，双数据集五页签 + 口径标签 + 来源标注 + 10 张截图
- [x] 图表清单与视觉复核（`docs/图表清单.md`，12 张图）
- [x] 全项目结果验收 16/16 PASS，pytest 全部通过
- [ ] 正式报告与答辩材料（本轮不做）
- [ ] Issue #7 亮点实验：本轮明确暂缓，不进入验收

## 协作约定

1. 任务在 GitHub **Issues** 里认领（7 条，见 `docs/分工与排期.md` 第三节）。
2. 每人一个分支，合并前开 PR，由技术负责人 review。
3. 提交信息写"做了什么"，不写"update"。
4. `data/` 和 `.venv/` 不进版本库，`.gitignore` 已配好。
5. 指标结果统一写进 `results/`，文件名带数据集前缀。

环境问题先查 `docs/环境安装.md` 的报错对照表，查不到再发群里。
