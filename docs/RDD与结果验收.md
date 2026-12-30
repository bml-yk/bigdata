# RDD Top-N 与结果验收

本部分由 7 号完成，代码位于 `src/06_rdd_topn.py` 和 `src/check_results.py`。目标不是重复输出一份
Top-N，而是用 RDD 与 DataFrame 两条独立实现路径相互验证，并把验收条件固化成可重复执行的脚本。

## 一、RDD 与 DataFrame 的区别

RDD 是 Spark 的底层弹性分布式数据集。`06_rdd_topn.py` 直接对 `(node_id, 1)` 键值对执行聚合，
每一步转换都对应明确的 RDD 算子。DataFrame 使用带名称和类型的列表达同一计算，由 Catalyst
优化器选择执行计划。两者最终都落到 Spark 的分布式执行层，但 API 和优化路径不同，因此适合交叉验证。

Facebook 是好友关系图，必须按无向图统计。对每条边 `(src, dst)`，两个端点都产生
`(node_id, 1)`，所以节点度数不会被漏算。节点 107 的最大无向度为 1,045，与 2 号、3 号已有结果一致。

## 二、关键算子

- `map`：把原始文本行解析为 `(src, dst)`，再在 DataFrame 路径中把列映射成统一的 `node_id`。
- `reduceByKey`：按节点汇总键值对 `(node_id, 1)`，得到每个节点的无向度。
- `takeOrdered`：按 `(-degree, node_id)` 排序，度数降序、节点 ID 升序，稳定性优于先全量排序再截断。

## 三、实际结果

| 排名 | 节点 ID | 无向度 |
|---:|---:|---:|
| 1 | 107 | 1045 |
| 2 | 1684 | 792 |
| 3 | 1912 | 755 |
| 4 | 3437 | 547 |
| 5 | 0 | 347 |
| 6 | 2543 | 294 |
| 7 | 2347 | 291 |
| 8 | 1888 | 254 |
| 9 | 1800 | 245 |
| 10 | 1663 | 235 |

RDD 与 DataFrame 两边均为 10 行，节点、度数和排序完全一致。两边独立读取后都得到
4,039 个节点和 88,234 条边。完整证据见 `results/topn_consistency.json`，差异字段为空：

- `nodes_only_in_rdd`: `[]`
- `nodes_only_in_dataframe`: `[]`
- `different_degrees`: `[]`
- `same_nodes`、`same_degrees`、`same_ranked_pairs`: 均为 `true`

## 四、自动检查

运行：

```powershell
.\.venv\Scripts\python.exe .\src\check_results.py
```

检查器读取现有产物，不硬编码 PASS，覆盖：

1. Facebook 4,039 节点 / 88,234 边；
2. LiveJournal 4,847,571 节点 / 68,993,773 边；
3. Facebook 无向度和最大无向度 1,045；
4. RDD / DataFrame Top10 节点、度数与顺序一致；
5. 结果 JSON 的 Facebook / LiveJournal 图类型；
6. `results/` 内 JSON、CSV 不包含机器绝对路径；
7. 大屏数据质量契约列出的结果文件全部存在。

任何一项失败都会打印 `FAIL` 并返回退出码 1。本文记录的是该版本检查器的实测结果 7/7 PASS；
后续 PR-2 及甲、乙的 PR 已把检查器扩展到 **16 项**（新增度分布、组件、社区、PageRank 等校验），
当前结果以 `results/final_acceptance.json` 的 16/16 PASS 为准。

## 五、预防的问题

检查脚本能拦截节点或边数对不上、把 Facebook 当有向图、两套 Top10 实现结果漂移、结果 JSON
丢失图类型、机器绝对路径泄漏，以及大屏引用不存在文件等问题。`dashboard_data_quality_contract.json`
给 6 号提供稳定的相对路径和 Top10 数据，避免接入时再次手工抄数。

本机验证时发现 Python 3.12 会让 PySpark 3.5.1 的 Python worker 异常退出；切换项目指定的
Python 3.11 后 RDD 冒烟测试和正式脚本均通过。Windows 退出时偶发 Spark 临时目录删除警告，
退出码和结果不受影响，属于仓库文档已记录的句柄释放现象。
