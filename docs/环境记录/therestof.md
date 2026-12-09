# 环境验收记录：therestof

## 机器环境

| 项目 | 实测值 |
|---|---|
| 操作系统 | Windows 10.0.26300（Windows 10 Home China 26H2） |
| 内存 | 31.4 GB |
| JDK | Temurin OpenJDK 17.0.20.1 |
| Python | 3.11.9 |
| PySpark | 3.5.1 |
| GraphFrames | 0.8.3-spark3.5-s_2.12，通过 |
| Hadoop winutils | 3.3.5，winutils.exe / hadoop.dll 均存在 |

## 验收结果

- smoke test：通过 5 / 5
- Facebook 节点数：4039
- Facebook 边数：88234
- Facebook 平均无向度：43.691
- Facebook 最大无向度：1045

## 执行命令

```powershell
.\.venv\Scripts\python.exe .\src\00_smoke_test.py
.\.venv\Scripts\python.exe .\src\download_data.py --dataset facebook
.\.venv\Scripts\python.exe .\src\01_load.py --dataset facebook
.\.venv\Scripts\python.exe .\src\02_degree.py --dataset facebook
.\.venv\Scripts\python.exe .\src\warehouse.py --dataset facebook
```

## 遇到的问题

`requirements.txt` 中固定的 pandas 3.1.2 在当前 Windows 环境导入时出现 `pandas_parser` DLL 加载失败。本机改用 pandas 2.2.3 后完成 CSV、JSON 和 matplotlib 出图，PySpark、GraphFrames 与 parquet 读写均正常。

LiveJournal 原站下载速度约为 0.5 MB/分钟，本机未完成 247 MB 全量文件下载；因此 LiveJournal 的正式数字暂时沿用仓库中已发布的全量汇总，未把本机结果伪装成全量复跑。
