# D：模块 6 Spark 优化实验室

## 目标与边界

模块 6 回答的不是“哪条耗时曲线最低”，而是“哪个配置最慢、慢在哪一阶段、
Shuffle/Spill/GC/任务分位数如何变化、优化是否保持业务输出一致”。

- 主责与实现：D；审核：组长、A。
- 代码：`src/network_lab/spark_experiments.py`；
- 页面：`src/dashboard_pages/spark_lab.py`；
- 测试：`tests/test_spark_lab.py`；
- 用户文档：本文件；
- 结果目录：`results/spark_lab/`；
- 原始 Spark Event Log：`.env/spark_lab_event_logs/`，不提交 Git。

实验室不是社交结构结论页。左侧切换数据集时，本页仍使用固定的 Facebook 基准
与明确标注的合成倾斜对照，页面会显示这一边界。

## 基准作业与输入

图基准为 `facebook` 清洗后的无向关系表（4,039 节点 / 88,234 条唯一边）：

1. 规范化并去重无向边；
2. 分别按 `src`、`dst` 聚合端点度数；
3. 将两张节点度数表与边表做等值 Join，形成 `enriched`；
4. 对 `enriched` 执行两个动作：基础校验聚合与按 `src_degree % 8` 分组聚合；
5. 将两个动作的计数和十进制整数总和规范化为 JSON 后计算 SHA-256。

所有图基准配置必须得到同一个输入签名与输出签名；耗时差异不能来自业务结果变化。

倾斜组使用固定合成数据：120,000 行、64 个键、每行值均为 1。平衡组键均匀分布；
倾斜组 90% 的行落在键 0，其余 10% 跨越全部 64 个键。两组总行数、总值和最终观测
键数相同，要求最终输出签名一致。该组是合成对照，不是真实用户行为。

## 七因素受控矩阵

每个配置在独立 Spark 应用中运行，静态配置不会相互污染。一次只改变一个主要因素。

| 因素组 | 唯一改变的因素 | 档位 |
|---|---|---|
| `shuffle_partitions` | `spark.sql.shuffle.partitions` | 8、64、400 |
| `aqe` | `spark.sql.adaptive.enabled` | on、off |
| `join_strategy` | 显式 Broadcast Join / Sort Merge Join | broadcast、sort_merge |
| `cache` | `enriched` 是否 cache 并复用于两个动作 | off、on |
| `checkpoint` | 是否 eager checkpoint 物化后复用 | off、on |
| `skew` | 合成键分布 | balanced、hot_key |
| `parallelism` | `spark.master` | `local[1]`、`local[4]`、`local-cluster[2,1,1024]` |

共 16 个配置。每档先预热 1 次，再正式运行 3 次；仪表板和汇总只使用 3 次正式结果
的中位数，同时保留全部原始运行。配置逐个串行运行，不与模块 2、3 的性能敏感任务并行。

## Event Log 证据

每次正式运行对应唯一 job group。解析器从 Spark Event Log 提取：

- 应用总耗时、job 跨度、阶段累计耗时和最慢阶段；
- Shuffle Read/Write 字节与记录数；
- 内存/磁盘 Spill、JVM GC、Executor Run/CPU 时间；
- 成功、失败、重试任务数与任务耗时 P50、P95、Max；
- SQL 物理计划中的 `Exchange`、Broadcast Join、Sort Merge Join；
- 原始 Event Log 文件名与 SHA-256。

机器调用点只保留脚本文件名和行号，不把绝对路径写入结果。

## 正式环境与结果

本次正式运行环境：

- Spark 3.5.1；
- Java 17.0.20.1；
- Python 3.11.9；
- Windows，逻辑 CPU 24，driver memory 2g；
- 每个配置独立 Spark 应用；多 Worker 组为本机 `local-cluster[2,1,1024]`，
  即两个独立 JVM Worker，不等同于独立分布式集群。

所有 16 个配置的预热与 3 次正式运行全部成功；图基准 14 个配置共享同一输入/输出
校验值，两个倾斜配置共享同一最终输出校验值。

| 因素组 | 对比 | 中位耗时变化 | 关键 Event Log 证据 |
|---|---|---:|---|
| Shuffle 分区 | 8 → 64 | 0.679 → 0.932 秒（**+37.3%**） | Shuffle 写 4.03 → 4.76 MB；任务 P95 43 → 114 ms |
| Shuffle 分区 | 8 → 400 | 0.679 → 0.720 秒（**+6.1%**） | Shuffle 写 4.03 → 5.59 MB；GC 14 → 22 ms |
| AQE | on → off | 0.774 → 3.167 秒（**+309.3%**） | 任务 21 → 400；Shuffle 写 4.50 → 6.15 MB；GC 18 → 141 ms |
| Join | Broadcast → Sort Merge | 0.874 → 0.980 秒（**+12.1%**） | Sort Merge 的 Shuffle 写 7.20 MB，高于 Broadcast 的 4.50 MB |
| Cache | off → on | 0.813 → 1.026 秒（**+26.2%**） | Shuffle 写虽减半到 2.27 MB，但任务 21 → 108、GC 9 → 59 ms |
| Checkpoint | off → on | 0.765 → 0.722 秒（**-5.6%**） | Shuffle 写减半到 2.25 MB、任务 21 → 15；两组标准差有重叠 |
| 合成倾斜 | 平衡 → 90% 热点键 | 0.181 → 0.221 秒（**+22.4%**） | 最终总行数/总值/观测键数一致；本小数据量下 Spill 均为 0 |
| 并行度 | `local[1]` → `local[4]` | 1.012 → 0.887 秒（**-12.3%**） | 该 88,234 边作业中四核本地并行更快 |
| 并行度 | `local[1]` → 两 Worker | 1.012 → 1.115 秒（**+10.2%**） | 两 Worker 的启动与通信/调度成本高于此规模作业收益 |

本机小作业上所有配置的内存 Spill 与磁盘 Spill 均为 0；页面仍展示实际采集值，
不能伪造 Spill，也不能把零值解释成任何规模下都不会 Spill。

## 复现命令

先在当前 PowerShell 中设置本机 JDK 与 Hadoop：

```powershell
$env:JAVA_HOME = "D:\jdk"
$env:HADOOP_HOME = "C:\path\to\hadoop"
$env:SPARK_LOCAL_IP = "127.0.0.1"
```

运行完整正式矩阵：

```powershell
.\.venv\Scripts\python.exe .\src\network_lab\spark_experiments.py --run-all --repeats 3 --warmup 1
```

中断后，只有在已存在状态的记录数与 Event Log 完整时才可显式复用：

```powershell
.\.venv\Scripts\python.exe .\src\network_lab\spark_experiments.py --run-all --repeats 3 --warmup 1 --resume
```

运行实验室测试和统一结果校验：

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_spark_lab.py -q
.\.venv\Scripts\python.exe .\src\validate_network_results.py
```

## 产出

```text
results/spark_lab/facebook_summary.json       统一结果信封、环境、检查门禁、解释
results/spark_lab/facebook_runs.csv           每配置预热 + 3 次正式运行及 Event Log 指标
results/spark_lab/facebook_aggregates.csv     每配置中位数、标准差与代表阶段
results/spark_lab/facebook_comparisons.csv    9 组相对基线的差异与文字解释
```

## 已知限制

- 耗时只代表本机受控环境，不能外推为集群性能，也不能解释成社交网络结构结论；
- 合成倾斜组不是真实用户行为；本机小数据量未触发 Spill；
- `local-cluster[2,1,1024]` 是本机多 JVM Worker，不是独立分布式集群；
- 原始 Event Log 位于忽略目录；仓库保存每次解析后的指标、最慢阶段和日志 SHA-256；
- 不同机器、后台负载和 JVM 启动状态会造成耗时波动，因此必须结合 3 次原始记录、
  标准差和 Event Log 证据解释，不能只挑最快的一次。
