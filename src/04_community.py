# -*- coding: utf-8 -*-
"""
04_community.py —— 社区检测与验证。

两个任务，互相独立：

    --task circles  （默认，快，出结论）
        在 ego-Facebook 的 10 个 ego 网络上跑 Louvain，
        和数据集自带的人工圈子（.circles）对答案，算 NMI。
        这条结论是"算法能还原多少人工划分"，属于负结果也能写的那种。

    --task lpa      （慢，跑大图）
        在 LiveJournal 上用 GraphFrames 的标签传播做社区检测，
        输出社区规模分布。

跑法：
    .venv\\Scripts\\python.exe src\\04_community.py --task circles
    .venv\\Scripts\\python.exe src\\04_community.py --task lpa --dataset livejournal --max-iter 10

产出：
    results/facebook_circles_nmi.csv     每个 ego 网络的 modularity 与 NMI
    results/<tag>_lpa_communities.csv    社区规模分布
    results/<tag>_lpa_stability.csv      LPA 多次独立运行记录（--repeat >= 2 时）
    figures/facebook_circles_nmi.png     NMI 柱状图
    figures/<tag>_community_sizes.png    社区规模分布图

负责人填写区：
    TODO 1  多归属圈子怎么算：现在取"第一个包含它的圈子"，改成按最大重叠算会更高，两种都试
    TODO 2  LPA 的稳定性：同样的图跑 10 次，看社区数量波动，这个实验很少有人做
    TODO 3  加一个 Leiden 或 Infomap 做对比，说明不是算法不行而是数据本身难分
"""
import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from common import RAW, load_edges, load_vertices, save_csv, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

FACEBOOK_DIR = RAW / "facebook" / "facebook"
EGOS = [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]


def nmi(a, b):
    """归一化互信息，不需要 sklearn。"""
    n = len(a)
    if n == 0:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    cab = Counter(zip(a, b))

    def entropy(c):
        return -sum((v / n) * math.log(v / n) for v in c.values())

    ha, hb = entropy(ca), entropy(cb)
    if ha == 0 or hb == 0:
        return 1.0
    mi = 0.0
    for (x, y), c in cab.items():
        pxy = c / n
        mi += pxy * math.log(pxy / ((ca[x] / n) * (cb[y] / n)))
    return mi / math.sqrt(ha * hb)


def read_edges(path):
    arr = np.loadtxt(path, dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def read_circles(path):
    circles = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ids = [int(x) for x in line.split() if x.strip().lstrip("-").isdigit()]
            if ids:
                circles.append(set(ids))
    return circles


def task_circles():
    import networkx as nx
    import community as community_louvain  # python-louvain

    rows = []
    for ego in EGOS:
        e_path = FACEBOOK_DIR / ("%d.edges" % ego)
        c_path = FACEBOOK_DIR / ("%d.circles" % ego)
        if not e_path.exists() or not c_path.exists():
            print("  跳过 %d（文件缺失）" % ego)
            continue

        edges = read_edges(e_path)
        g = nx.Graph()
        g.add_edges_from(map(tuple, edges))
        circles = read_circles(c_path)

        # 人工标注：节点 -> 第一个包含它的圈子编号；不属于任何圈子的记为 -1
        truth = {}
        for idx, c in enumerate(circles):
            for node in c:
                if node in g.nodes and node not in truth:
                    truth[node] = idx

        part = community_louvain.best_partition(g, random_state=42)
        mod = community_louvain.modularity(part, g)

        # 只在有人工标注的节点上对答案
        common_nodes = [n for n in truth if n in part]
        if common_nodes:
            score = nmi([truth[n] for n in common_nodes], [part[n] for n in common_nodes])
        else:
            score = float("nan")

        rows.append({
            "ego": ego,
            "nodes": g.number_of_nodes(),
            "edges": g.number_of_edges(),
            "circles": len(circles),
            "labelled_nodes": len(common_nodes),
            "modularity": round(mod, 4),
            "nmi": round(score, 4),
        })
        print("  ego %-5d 节点 %-5d 圈子 %-3d modularity %.3f  NMI %.3f"
              % (ego, g.number_of_nodes(), len(circles), mod, score))

    import pandas as pd
    df = pd.DataFrame(rows)
    save_csv(df, "facebook_circles_nmi")
    save_json({
        "egos": len(df),
        "mean_nmi": round(float(df["nmi"].mean()), 4),
        "mean_modularity": round(float(df["modularity"].mean()), 4),
        "note": "NMI 越低说明纯拓扑方法越还原不了人工划分的圈子",
    }, "facebook_circles_summary")

    ps.setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.bar(df["ego"].astype(str), df["nmi"], color=ps.COLORS[1])
    ax.axhline(df["nmi"].mean(), linestyle="--", color=ps.COLORS[3],
               label="均值 %.3f" % df["nmi"].mean())
    ax.set_xlabel("ego 网络编号")
    ax.set_ylabel("NMI（与人工圈子的一致性）")
    ax.set_title("Louvain 对人工圈子的还原度")
    ax.set_ylim(0, 1)
    ax.legend()
    ps.savefig(fig, "facebook_circles_nmi.png")

    print("\n===== 社区检测验证结论 =====")
    print("  10 个 ego 网络，平均 NMI %.3f，平均 modularity %.3f"
          % (df["nmi"].mean(), df["modularity"].mean()))
    print("  NMI 明显低于 1 说明：光靠拓扑结构还原不了人工划分的圈子")


def run_lpa_once(tag, max_iter, driver_memory, partitions):
    """跑一次完整的 LPA（新建 SparkSession -> 加载图 -> 标签传播 -> 收回结果）。

    独立成函数是为了稳定性实验能反复调用：每次都用全新的 SparkSession，
    保证几次运行之间除了算法本身的执行过程外没有共享状态。
    返回 (社区规模 DataFrame, 节点数, 秒表读数)。
    """
    from spark_session import get_spark
    from graphframes import GraphFrame
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    spark = get_spark("04_lpa_" + tag, driver_memory=driver_memory,
                      shuffle_partitions=partitions)
    vertices = load_vertices(spark, tag).cache()
    edges = load_edges(spark, tag).cache()

    g = GraphFrame(vertices, edges)
    t = time.perf_counter()
    lp = g.labelPropagation(maxIter=max_iter).cache()
    n_nodes = lp.count()
    print("[%.1fs] 标签传播完成，节点 %d" % (time.perf_counter() - t, n_nodes))

    sizes = (lp.groupBy("label").count().withColumnRenamed("count", "size")
             .orderBy(F.desc("size")))
    pdf = sizes.toPandas()
    pdf.insert(0, "dataset", tag)
    elapsed = time.perf_counter() - t0
    spark.stop()
    return pdf, n_nodes, elapsed


def plot_community_sizes(pdf, tag):
    """社区规模分布图：横轴社区排名（log），纵轴社区大小（log）。"""
    ps.setup()
    import matplotlib.pyplot as plt
    sizes = pdf["size"].sort_values(ascending=False)
    fig, ax = plt.subplots()
    ax.plot(range(1, len(sizes) + 1), sizes, marker="o", markersize=3,
            linewidth=0, alpha=0.7, color=ps.COLORS[0])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("社区排名（按大小）")
    ax.set_ylabel("社区大小（节点数）")
    ax.set_title("LPA 社区规模分布（%s）" % tag)
    ps.savefig(fig, "%s_community_sizes.png" % tag)


def task_lpa(tag, max_iter, driver_memory, partitions, repeat=1):
    # GraphFrames 的 labelPropagation 没有随机种子参数：初始标签固定为
    # 顶点自身 id，迭代时取邻接最小标签，算法层面是确定性的。
    # 所以稳定性实验只能靠多次独立运行来检验，seed 一栏如实记录 not_supported。
    runs = []
    pdf = None
    n_nodes = 0
    for run_no in range(1, repeat + 1):
        print("===== LPA 第 %d/%d 次独立运行 =====" % (run_no, repeat))
        pdf, n_nodes, elapsed = run_lpa_once(tag, max_iter, driver_memory, partitions)
        save_csv(pdf, "%s_lpa_communities" % tag)
        plot_community_sizes(pdf, tag)

        largest = int(pdf["size"].iloc[0]) if len(pdf) else 0
        runs.append({
            "run": run_no,
            "seed": "not_supported",
            "max_iter": max_iter,
            "nodes": n_nodes,
            "communities": int(len(pdf)),
            "largest_community": largest,
            "largest_ratio": round(largest / n_nodes, 4) if n_nodes else None,
            "elapsed_seconds": round(elapsed, 1),
        })
        print("  社区数 %d，最大社区占比 %.2f%%，耗时 %.1f 秒"
              % (len(pdf), 100 * largest / max(n_nodes, 1), elapsed))

    import pandas as pd
    df = pd.DataFrame(runs)
    if repeat > 1:
        save_csv(df, "%s_lpa_stability" % tag)

    save_json({
        "dataset": tag,
        "max_iter": max_iter,
        "repeat": repeat,
        "seed": "not_supported（GraphFrames LPA 无随机种子参数，稳定性来自多次独立运行）",
        "nodes": runs[0]["nodes"],
        "communities": int(len(pdf)),
        "communities_min": min(r["communities"] for r in runs),
        "communities_max": max(r["communities"] for r in runs),
        "largest_community": runs[0]["largest_community"],
        "largest_ratio": runs[0]["largest_ratio"],
        "largest_ratio_min": min(r["largest_ratio"] for r in runs),
        "largest_ratio_max": max(r["largest_ratio"] for r in runs),
        "note": "LPA 在有些图上会把大多数节点并进一个超大社区，这是它的已知缺陷",
    }, "%s_lpa_summary" % tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["circles", "lpa"], default="circles")
    ap.add_argument("--dataset", default="livejournal")
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument("--partitions", type=int, default=400)
    ap.add_argument("--repeat", type=int, default=1,
                    help="LPA 独立运行次数，>=2 时额外输出 <tag>_lpa_stability.csv")
    args = ap.parse_args()

    if args.task == "circles":
        task_circles()
    else:
        task_lpa(args.dataset, args.max_iter, args.driver_memory,
                 args.partitions, repeat=args.repeat)


if __name__ == "__main__":
    main()