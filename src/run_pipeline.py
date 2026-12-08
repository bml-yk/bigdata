# -*- coding: utf-8 -*-
"""
run_pipeline.py —— 1 号数据任务的统一入口。

按顺序执行：
    1. 01_load.py：原始边表 -> parquet
    2. warehouse.py：parquet -> Spark SQL ADS 汇总层

用法：
    .venv\\Scripts\\python.exe src\\run_pipeline.py --dataset facebook
    .venv\\Scripts\\python.exe src\\run_pipeline.py --dataset livejournal
    .venv\\Scripts\\python.exe src\\run_pipeline.py --dataset livejournal --sample-frac 0.01
    .venv\\Scripts\\python.exe src\\run_pipeline.py --dataset livejournal --skip-load
"""
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["facebook", "livejournal"])
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--sample-mode", choices=["edge", "node"], default="edge")
    parser.add_argument("--dedup", action="store_true")
    parser.add_argument("--skip-load", action="store_true")
    parser.add_argument("--skip-warehouse", action="store_true")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--driver-memory", default="6g")
    parser.add_argument("--partitions", type=int, default=400)
    return parser.parse_args()


def tag_of(dataset, sample_frac, sample_mode):
    if sample_frac >= 1.0:
        return dataset
    percentage = int(round(sample_frac * 100))
    return "%s_%s%d" % (
        dataset,
        "e" if sample_mode == "edge" else "n",
        percentage,
    )


def run_step(name, command):
    print("\n===== %s =====" % name, flush=True)
    print(" ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main():
    args = parse_args()
    tag = tag_of(args.dataset, args.sample_frac, args.sample_mode)

    if not args.skip_load:
        command = [
            sys.executable,
            str(SRC / "01_load.py"),
            "--dataset",
            args.dataset,
            "--sample-frac",
            str(args.sample_frac),
            "--sample-mode",
            args.sample_mode,
            "--driver-memory",
            args.driver_memory,
            "--partitions",
            str(args.partitions),
        ]
        if args.dedup:
            command.append("--dedup")
        run_step("ODS -> DWD：清洗并写入 parquet", command)

    if not args.skip_warehouse:
        run_step(
            "DWD -> ADS：Spark SQL 数据仓库汇总",
            [
                sys.executable,
                str(SRC / "warehouse.py"),
                "--dataset",
                tag,
                "--topk",
                str(args.topk),
                "--driver-memory",
                args.driver_memory,
                "--partitions",
                str(args.partitions),
            ],
        )

    print("\n流水线完成：" + tag, flush=True)


if __name__ == "__main__":
    main()
