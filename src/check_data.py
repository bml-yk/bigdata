# -*- coding: utf-8 -*-
"""
check_data.py —— 数据一致性检查。

拿到别人给的 parquet，先跑这个，确认数据没坏、没漏、没抽样。
任何人怀疑"我的数字和别人不一样"时，第一件事也是跑它。

跑法：
    .venv\\Scripts\\python.exe src\\check_data.py
    .venv\\Scripts\\python.exe src\\check_data.py --tag livejournal
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EXPECTED, PARQUET, edges_path, vertices_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="只查某一份数据，如 livejournal")
    args = ap.parse_args()

    if not PARQUET.exists():
        print("data/parquet 不存在，先跑 01_load.py")
        return

    tags = [args.tag] if args.tag else sorted(p.name for p in PARQUET.iterdir() if p.is_dir())
    if not tags:
        print("data/parquet 下没有数据")
        return

    from spark_session import get_spark
    spark = get_spark("check_data", master="local[2]", driver_memory="3g", shuffle_partitions=8)

    all_ok = True
    for tag in tags:
        ep, vp = edges_path(tag), vertices_path(tag)
        print("\n[%s]" % tag)
        if not ep.exists():
            print("  边表缺失：%s" % ep)
            all_ok = False
            continue

        n_edges = spark.read.parquet(str(ep)).count()
        n_nodes = spark.read.parquet(str(vp)).count() if vp.exists() else None

        # 抽样出来的 tag 带 _e10 这类后缀，不做官方值比对
        base = tag.split("_")[0]
        exp = EXPECTED.get(base) if tag == base else None

        def line(label, got, want=None):
            nonlocal all_ok
            if want is None:
                print("  %-8s %-12s（抽样/非官方口径，不比对）" % (label, got))
                return
            ok = (got == want)
            all_ok = all_ok and ok
            print("  %-8s %-12s 期望 %-12s %s" % (label, got, want, "✓" if ok else "✗ 不一致"))

        line("边数", n_edges, exp["edges"] if exp else None)
        line("节点数", n_nodes, exp["nodes"] if exp else None)

        # 抽样数据至少要有边，防止写到一半中断留下的空目录
        if n_edges == 0:
            print("  ✗ 边数为 0，这份数据不可用")
            all_ok = False

    spark.stop()
    print("\n结论：" + ("全部通过" if all_ok else "存在不一致，先别往下做分析"))


if __name__ == "__main__":
    main()