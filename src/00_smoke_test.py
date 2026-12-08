# -*- coding: utf-8 -*-
"""
00_smoke_test.py —— 环境体检。装完环境必须先跑通这个再谈分析。

跑法：
    .venv\\Scripts\\python.exe src\\00_smoke_test.py

期望：通过 5 / 5，退出码 0。
"""
import shutil
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spark_session import get_spark, GF_JAR, TMP_DIR  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402

OUT_DIR = TMP_DIR / "_smoke"
results = []


def check(name):
    def deco(fn):
        print("\n>>> " + name)
        try:
            detail = fn()
            results.append((name, True, detail or ""))
            print("    [PASS] " + str(detail or ""))
        except Exception as e:  # noqa: BLE001
            results.append((name, False, repr(e)))
            print("    [FAIL] " + repr(e))
            traceback.print_exc(limit=3)
        return fn
    return deco


print("Python     :", sys.version.split()[0], "|", sys.executable)
print("graphframes:", GF_JAR.exists(), str(GF_JAR))
print("checkpoint :", TMP_DIR / "ckpt")

spark = None


@check("1. 启动 SparkSession")
def _start():
    global spark
    spark = get_spark("00_smoke_test", master="local[2]", driver_memory="2g",
                      shuffle_partitions=8)
    return "Spark " + spark.version


@check("2. DataFrame 基本计算")
def _df():
    df = spark.createDataFrame([(1, "a"), (2, "b"), (3, "c")], ["id", "val"])
    return "count = %d" % df.count()


@check("3. 写 / 读 parquet（验证 winutils 与 hadoop.dll）")
def _parquet():
    path = OUT_DIR / "parquet_test"
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    df = spark.range(0, 1000).withColumn("grp", F.col("id") % 7)
    df.write.mode("overwrite").parquet(str(path))
    n = spark.read.parquet(str(path)).count()
    if n != 1000:
        raise ValueError("读回行数不对: %d" % n)
    return "round-trip 1000 行 OK"


@check("4. GraphFrames 导入 + 建图")
def _gf():
    from graphframes import GraphFrame
    v = spark.createDataFrame([(1, "a"), (2, "b"), (3, "c"), (4, "d")], ["id", "name"])
    e = spark.createDataFrame([(1, 2), (2, 3), (1, 3), (3, 4)], ["src", "dst"])
    g = GraphFrame(v, e)
    return "顶点 %d / 边 %d" % (g.vertices.count(), g.edges.count())


@check("5. PageRank / 连通分量 / 标签传播")
def _algo():
    from graphframes import GraphFrame
    v = spark.createDataFrame([(1, "a"), (2, "b"), (3, "c"), (4, "d")], ["id", "name"])
    e = spark.createDataFrame([(1, 2), (2, 3), (1, 3), (3, 4)], ["src", "dst"])
    g = GraphFrame(v, e)
    pr = g.pageRank(resetProbability=0.15, maxIter=5)
    cc = g.connectedComponents()
    lp = g.labelPropagation(maxIter=5)
    top = pr.vertices.orderBy(F.desc("pagerank")).limit(1).collect()[0]
    return "PageRank top=%s(%.3f)；连通分量=%d；LPA 标签=%d" % (
        top["id"], top["pagerank"],
        cc.select("component").distinct().count(),
        lp.select("label").distinct().count(),
    )


print("\n" + "=" * 56)
ok = sum(1 for _, s, _ in results if s)
for name, s, detail in results:
    print(("  PASS  " if s else "  FAIL  ") + name + ("" if s else "  ->  " + str(detail)[:160]))
print("-" * 56)
print("通过 %d / %d" % (ok, len(results)))

if spark:
    spark.stop()
shutil.rmtree(OUT_DIR, ignore_errors=True)
sys.exit(0 if ok == len(results) else 1)