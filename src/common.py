# -*- coding: utf-8 -*-
"""
common.py —— 全组共用的路径与读写工具。

所有脚本都从这里拿数据路径、写结果，保证四个人的输出落在同一套规范里。
不要在脚本里硬编码 C:\\Bigdata\\... ，一律用这里的函数。
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
PARQUET = PROJECT_ROOT / "data" / "parquet"
RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"

# 数据校验基准（官方文档值）。抽样结果不要拿这个比。
EXPECTED = {
    "facebook": {"edges": 88234, "nodes": 4039},
    "livejournal": {"edges": 68993773, "nodes": 4847571},
}


def edges_path(tag):
    """tag 形如 facebook / livejournal / livejournal_e10"""
    return PARQUET / tag / "edges"


def vertices_path(tag):
    return PARQUET / tag / "vertices"


def load_edges(spark, tag, undirected=False):
    """读 parquet 边表。

    undirected=True 时返回无向简单投影：删除自环，把端点规范成
    ``(min(src,dst), max(src,dst))``，再按无序端点对去重。GraphX LPA
    会沿每条边向两端发送消息，因此不需要再保留一条反向行；否则互惠边
    或手工 union 出的反向边会让同一邻居关系获得双倍消息权重。
    """
    p = edges_path(tag)
    if not p.exists():
        raise FileNotFoundError(
            "找不到 %s，先跑： python src/01_load.py --dataset %s" % (p, tag.split("_")[0])
        )
    df = spark.read.parquet(str(p)).selectExpr("cast(src as long) as src", "cast(dst as long) as dst")
    if undirected:
        df = (
            df.where("src is not null and dst is not null and src <> dst")
            .selectExpr(
                "CASE WHEN src < dst THEN src ELSE dst END AS src",
                "CASE WHEN src < dst THEN dst ELSE src END AS dst",
            )
            .dropDuplicates(["src", "dst"])
        )
    return df


def load_vertices(spark, tag):
    p = vertices_path(tag)
    if not p.exists():
        raise FileNotFoundError("找不到 %s，01_load.py 加 --no-vertices 时不会生成顶点表" % p)
    return spark.read.parquet(str(p)).selectExpr("cast(id as long) as id")


def save_csv(pdf, name):
    """把 pandas 结果写成 results/<name>.csv，返回路径。"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / (name + ".csv")
    pdf.to_csv(path, index=False, encoding="utf-8-sig")
    print("  已写出 %s（%d 行）" % (path, len(pdf)))
    return path


def save_json(obj, name):
    import json
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / (name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print("  已写出 %s" % path)
    return path