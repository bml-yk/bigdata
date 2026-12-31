# -*- coding: utf-8 -*-
"""
全组共用的 SparkSession 工厂。

为什么要有这个文件：
Windows 上跑 Spark 有三个必踩的坑，写在这里集中处理，其他人 import 即可，不要再各自摸索。
    1. 缺 winutils/hadoop.dll  -> 写 parquet 直接报 UnsatisfiedLinkError
    2. PYSPARK_PYTHON 没指定   -> Spark 去调应用商店的 python 别名，任务一跑就 Connection reset
    3. 没设 checkpointDir      -> GraphFrames 的 PageRank 直接抛 IOException

用法：
    from spark_session import get_spark
    spark = get_spark("01_degree")
"""
import os
import sys
from collections.abc import Mapping
from pathlib import Path

# 项目根目录 = src 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# graphframes 的 Python 包随仓库分发，放在 vendor/ 下，import 时自动生效
_VENDOR = PROJECT_ROOT / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

_JAR_NAME = "graphframes-0.8.3-spark3.5-s_2.12.jar"
_JAR_CANDIDATES = [PROJECT_ROOT / "lib" / _JAR_NAME,
                   PROJECT_ROOT / ".tools" / "spark-jars" / _JAR_NAME]
GF_JAR = next((p for p in _JAR_CANDIDATES if p.exists()), _JAR_CANDIDATES[0])

TMP_DIR = PROJECT_ROOT / ".env" / "spark-tmp"

DEFAULT_JAVA_HOME = r"C:\Program Files\Java\jdk-17.0.4.1"
DEFAULT_HADOOP_HOME = r"C:\hadoop"


def _bootstrap_env():
    """把三个坑一次性填掉。必须在创建 SparkSession 之前执行。"""
    java_home = os.environ.get("JAVA_HOME") or DEFAULT_JAVA_HOME
    hadoop_home = os.environ.get("HADOOP_HOME") or DEFAULT_HADOOP_HOME

    if not Path(java_home, "bin", "java.exe").exists():
        raise RuntimeError("找不到 JDK：" + java_home + " 请先确认 JAVA_HOME")
    if not Path(hadoop_home, "bin", "winutils.exe").exists():
        raise RuntimeError("找不到 winutils：" + hadoop_home + r"\bin\winutils.exe")

    os.environ["JAVA_HOME"] = java_home
    os.environ["HADOOP_HOME"] = hadoop_home
    os.environ["PATH"] = str(Path(hadoop_home, "bin")) + os.pathsep + os.environ.get("PATH", "")
    os.environ["JAVA_TOOL_OPTIONS"] = r"-Djava.library.path=" + str(Path(hadoop_home, "bin"))

    # 坑 2：worker 必须用当前解释器，不能是 Windows 商店版 python
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def get_spark(app_name="bigdata", master="local[*]", driver_memory="6g",
              shuffle_partitions=400, with_graphframes=True, extra_conf=None):
    """返回一个配好的 SparkSession。"""
    _bootstrap_env()

    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .config("spark.local.dir", str(TMP_DIR / "local"))
    )

    if with_graphframes:
        if not GF_JAR.exists():
            raise RuntimeError("找不到 graphframes jar：" + str(GF_JAR))
        builder = builder.config("spark.jars", str(GF_JAR))

    if extra_conf is not None:
        if not isinstance(extra_conf, Mapping):
            raise TypeError("extra_conf 必须是映射")
        for key, value in extra_conf.items():
            if not isinstance(key, str) or not key:
                raise ValueError("extra_conf 的键必须是非空字符串")
            if value is None:
                continue
            builder = builder.config(str(key), str(value))

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # 坑 3：GraphFrames 的 PageRank 等算法强制要求 checkpoint 目录
    ckpt = TMP_DIR / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    spark.sparkContext.setCheckpointDir(str(ckpt))

    return spark


if __name__ == "__main__":
    s = get_spark("env_check", master="local[2]", driver_memory="2g", shuffle_partitions=8)
    print("Spark 版本 :", s.version)
    print("Python     :", sys.executable)
    print("graphframes:", GF_JAR.exists(), GF_JAR.name)
    print("checkpoint :", TMP_DIR / "ckpt")

    df = s.createDataFrame([(1, 10), (1, 11), (2, 20)], ["src", "dst"])
    deg = df.groupBy("src").count()
    print("样例 groupBy 结果：")
    deg.show()

    try:
        from graphframes import GraphFrame
        g = GraphFrame(df.withColumnRenamed("src", "id"), df)
        pr = g.pageRank(resetProbability=0.15, maxIter=3)
        print("GraphFrames PageRank 可用，顶点数 =", pr.vertices.count())
    except Exception as e:
        print("GraphFrames 自检失败：", repr(e))

    s.stop()
    print("\n环境自检完成。")
