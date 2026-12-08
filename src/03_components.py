# -*- coding: utf-8 -*-
"""
03_components.py —— 连通性分析（弱连通 vs 强连通）。

这是全组最值钱的一条结论：有向图里"能走到"和"能互相走到"差多远。
如果强连通远小于弱连通，就说明整个网络是靠单向关注维系的。

技术路线（已实测）：
    弱连通  -> Spark GraphFrames，能扛千万级边，这是"大数据"部分的门面
    强连通  -> networkx。GraphFrames 的 stronglyConnectedComponents 在小图上会卡死
               在单任务阶段（0+1)/1，实测 5 分钟不动，不要用。
               图规模小的时候 networkx 秒出，规模大就跳过并提示先抽样。

跑法：
    .venv\\Scripts\\python.exe src\\03_components.py --dataset facebook
    .venv\\Scripts\\python.exe src\\03_components.py --dataset livejournal_e10

注意：ego-Facebook 是无向图，强连通对它没有意义，脚本会自动跳过并说明原因。
      强弱对比的结论只能在有向图 LiveJournal 上出，且需要先抽样（全量 6899 万边超出 networkx 能力）。

产出：
    results/<tag>_components_sizes.csv     分量规模（kind 列区分 weak / strong）
    results/<tag>_components_summary.json  分量数、最大占比、强弱比
    figures/<tag>_components.png           前 20 大弱连通分量

负责人填写区：
    TODO 1  k-core 分解（剥离度小于 k 的节点，迭代），输出核心节点占比
    TODO 2  LiveJournal 全量的强连通：装 scipy，用 scipy.sparse.csgraph.connected_components
            的 connection='strong'，比 networkx 省内存
    TODO 3  把"强/弱比值"写成一句话结论，配一个具体数字
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import get_spark  # noqa: E402
from common import load_edges, load_vertices, save_csv, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

from pyspark.sql import functions as F  # noqa: E402
from graphframes import GraphFrame  # noqa: E402

# 超过这个边数就不走 networkx，避免吃光内存
NETWORKX_EDGE_LIMIT = 3_000_000

# 本身是无向图的数据集：每对好友只记一次，强连通和弱连通等价，
# 硬算 SCC 会得到"N 个分量、每个只有 1 个节点"的假结论，必须跳过。
UNDIRECTED_DATASETS = {"facebook"}


def weak_components(spark, tag, vertices):
    """Spark 弱连通。返回 (统计, 规模分布 DataFrame)。"""
    und = load_edges(spark, tag, undirected=True).cache()
    n_und = und.count()
    print("  对称化后的无向边数: %d" % n_und)

    g = GraphFrame(vertices, und)
    cc = g.connectedComponents().cache()
    n_nodes = cc.count()

    sizes = (cc.groupBy("component").count()
             .withColumnRenamed("count", "size")
             .orderBy(F.desc("size")))
    pdf = sizes.toPandas()
    n_comp = len(pdf)
    biggest = int(pdf["size"].iloc[0]) if n_comp else 0

    stats = {
        "kind": "weak",
        "undirected_edges": n_und,
        "count": n_comp,
        "biggest": biggest,
        "biggest_ratio": round(biggest / n_nodes, 6) if n_nodes else None,
        "second_biggest": int(pdf["size"].iloc[1]) if n_comp > 1 else 0,
        "nodes_outside_biggest": int(n_nodes - biggest),
    }
    return stats, pdf, n_nodes


def strong_components_nx(tag, n_edges):
    """networkx 强连通。图太大就返回 None。"""
    if n_edges > NETWORKX_EDGE_LIMIT:
        print("  边数 %d 超过 networkx 上限 %d，跳过强连通。" % (n_edges, NETWORKX_EDGE_LIMIT))
        print("  建议：先跑抽样版本（--dataset livejournal_e10），或按 TODO 2 改用 scipy。")
        return None

    import networkx as nx
    import pandas as pd
    import pyarrow.parquet as pq

    from common import edges_path
    # 小图直接用 pyarrow 读，比走 Spark 快得多
    tbl = pq.read_table(str(edges_path(tag)), columns=["src", "dst"])
    g = nx.DiGraph()
    g.add_edges_from(zip(tbl.column("src").to_numpy(), tbl.column("dst").to_numpy()))

    sizes = sorted((len(c) for c in nx.strongly_connected_components(g)), reverse=True)
    n_nodes = g.number_of_nodes()
    biggest = sizes[0] if sizes else 0

    df = pd.DataFrame({"size": sizes})
    stats = {
        "kind": "strong",
        "count": len(sizes),
        "biggest": biggest,
        "biggest_ratio": round(biggest / n_nodes, 6) if n_nodes else None,
        "second_biggest": sizes[1] if len(sizes) > 1 else 0,
        "nodes_outside_biggest": int(n_nodes - biggest),
        "engine": "networkx",
    }
    return stats, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="facebook")
    ap.add_argument("--force-scc", action="store_true",
                    help="强制算强连通，仅用于验证代码路径，无向数据集上结果没有意义")
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument("--partitions", type=int, default=400)
    args = ap.parse_args()
    tag = args.dataset
    t0 = time.perf_counter()

    spark = get_spark("03_components_" + tag, driver_memory=args.driver_memory,
                      shuffle_partitions=args.partitions)

    vertices = load_vertices(spark, tag).cache()
    n_nodes = vertices.count()
    n_edges = load_edges(spark, tag).count()
    print("[%.1fs] 顶点 %d / 有向边 %d" % (time.perf_counter() - t0, n_nodes, n_edges))

    # ---------- 弱连通 ----------
    t = time.perf_counter()
    weak_stats, weak_pdf, _ = weak_components(spark, tag, vertices)
    print("[%.1fs] 弱连通：%d 个分量，最大 %d（%.2f%%）"
          % (time.perf_counter() - t, weak_stats["count"], weak_stats["biggest"],
             weak_stats["biggest_ratio"] * 100))
    weak_pdf.insert(0, "dataset", tag)
    weak_pdf.insert(1, "kind", "weak")

    # ---------- 强连通 ----------
    t = time.perf_counter()
    base = tag.split("_")[0]
    frames = [weak_pdf]
    strong_stats = None
    if base in UNDIRECTED_DATASETS and not args.force_scc:
        print("  [跳过强连通] %s 本身是无向图，每对好友只记录一次，"
              "强连通与弱连通等价，算出来的多分量是假象。" % base)
        print("  强弱对比只在有向图 LiveJournal 上才有意义。")
    else:
        strong_out = strong_components_nx(tag, n_edges)
        if strong_out:
            strong_stats, strong_pdf = strong_out
            strong_pdf.insert(0, "dataset", tag)
            strong_pdf.insert(1, "kind", "strong")
            frames.append(strong_pdf)
            print("[%.1fs] 强连通：%d 个分量，最大 %d（%.2f%%）"
                  % (time.perf_counter() - t, strong_stats["count"], strong_stats["biggest"],
                     strong_stats["biggest_ratio"] * 100))

    import pandas as pd
    save_csv(pd.concat(frames, ignore_index=True), "%s_components_sizes" % tag)

    summary = {
        "dataset": tag,
        "nodes": n_nodes,
        "directed_edges": n_edges,
        "weak": weak_stats,
        "strong": strong_stats,
        "strong_over_weak": (round(strong_stats["biggest"] / weak_stats["biggest"], 4)
                             if strong_stats and weak_stats["biggest"] else None),
        "max_core_ratio": None,   # TODO 1
    }
    save_json(summary, "%s_components_summary" % tag)

    # ---------- 图 ----------
    ps.setup()
    import matplotlib.pyplot as plt
    top = weak_pdf.head(20)
    fig, ax = plt.subplots()
    ax.bar(range(len(top)), top["size"], color=ps.COLORS[0])
    ax.set_yscale("log")
    ax.set_xlabel("分量排名")
    ax.set_ylabel("节点数（对数轴）")
    ax.set_title("%s 前 20 大弱连通分量" % tag)
    ps.savefig(fig, "%s_components.png" % tag)

    print("\n===== 连通性结论 =====")
    print("  弱连通：%d 个分量，最大占 %.2f%%"
          % (weak_stats["count"], weak_stats["biggest_ratio"] * 100))
    if strong_stats:
        print("  强连通：%d 个分量，最大占 %.2f%%"
              % (strong_stats["count"], strong_stats["biggest_ratio"] * 100))
        print("  强/弱 = %.2f —— 小于 1 就说明存在大量单向关系"
              % summary["strong_over_weak"])
    print("  总耗时 %.1f 秒" % (time.perf_counter() - t0))

    spark.stop()


if __name__ == "__main__":
    main()