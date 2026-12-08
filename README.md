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
docs/           环境安装、数据说明、分工排期
data/raw/       原始数据（不进版本库）
data/parquet/   清洗后的中间数据（不进版本库）
results/        指标结果 CSV / JSON（进版本库，大家看同一份数）
figures/        图表输出
lib/            graphframes jar（随仓库分发）
vendor/         graphframes 的 Python 包（随仓库分发）
```

## 快速开始

前提：装好 JDK 17 和 Python 3.11，详见 `docs/环境安装.md`。

```bat
:: 1. 建虚拟环境（只需一次）
D:\App\Python311\python.exe -m venv .venv

:: 2. 装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

:: 3. 环境自检，必须跑出「通过 5 / 5」
.venv\Scripts\python.exe src\00_smoke_test.py

:: 4. 数据落地（先下数据，见 docs/数据说明.md）
.venv\Scripts\python.exe src\01_load.py --dataset facebook
.venv\Scripts\python.exe src\01_load.py --dataset livejournal
```

**注意**：不要自己写 `SparkSession.builder`，统一用 `src/spark_session.py` 里的 `get_spark()`。
Windows 上 Spark 的三个坑（winutils、worker 解释器、checkpoint）都在那里处理好了。

## 脚本清单

| 脚本 | 作用 | 状态 |
|---|---|---|
| `00_smoke_test.py` | 环境体检 | 已完成 |
| `01_load.py` | 清洗边表、抽样、存 parquet、输出体检报告 | 已完成 |
| `02_degree.py` | 度分布、幂律拟合、Top 节点 | 待写 |
| `03_components.py` | 强弱连通分量、k-core | 待写 |
| `04_community.py` | 标签传播 / Louvain、ego 网络 NMI 验证 | 待写 |
| `05_scale_test.py` | 不同规模下的耗时曲线 | 待写 |

## 当前进度

- [x] 环境底座（Spark 3.5.1 + GraphFrames 0.8.3）跑通，本机 5/5
- [x] 数据下载：Facebook 已落地并验证（4,039 / 88,234）
- [ ] LiveJournal 全量清洗（等全组装好环境后一起跑）
- [ ] 四项分析
- [ ] 报告与答辩

## 协作约定

1. 每人一个分支，合并前开 PR，由技术负责人 review。
2. 提交信息写"做了什么"，不写"update"。
3. `data/` 和 `.venv/` 不进版本库，`.gitignore` 已配好。
4. 指标结果统一写进 `results/`，文件名带数据集前缀。

环境问题先查 `docs/环境安装.md` 的报错对照表，查不到再发群里。