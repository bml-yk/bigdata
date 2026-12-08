# 环境验收记录：bml-yk

## 机器环境

| 项目 | 实测值 |
|---|---|
| 操作系统 | Windows 11 家庭版 |
| 内存 | 约 13.8GB 可用 |
| JDK | 17.0.4.1 |
| Python | 3.11.9 |
| PySpark | 3.5.1 |
| GraphFrames | 0.8.3-spark3.5-s_2.12 |
| Hadoop winutils | 3.3.5 |

## 验收结果

- `src/00_smoke_test.py`：通过 5 / 5；
- Facebook 节点数：4,039；
- Facebook 边数：88,234；
- 最大出度：1,043；
- 最大入度：251；
- 平均出度：21.846；
- parquet 已写入 `data/parquet/facebook/edges` 和 `data/parquet/facebook/vertices`。

## 执行命令

```powershell
.\.venv\Scripts\python.exe .\src\00_smoke_test.py
.\.venv\Scripts\python.exe .\src\01_load.py --dataset facebook
```

## 环境说明

- Spark 以 `local[*]` 模式运行；
- GraphFrames jar 从仓库 `lib/` 加载；
- GraphFrames Python 包从仓库 `vendor/` 加载；
- `JAVA_HOME` 指向 JDK 17；
- `HADOOP_HOME` 指向 `C:\hadoop`。

任务结束时会打印 `ShutdownHookManager: Exception while deleting Spark temp dir`。这是 Windows 文件句柄尚未释放导致的临时目录删除失败，不影响 smoke test、parquet 写入或分析结果。
