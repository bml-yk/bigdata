# -*- coding: utf-8 -*-
"""
05_scale_test.py —— PageRank 规模、并行度与 shuffle 调参实验。

正式工作量固定为 GraphFrames PageRank，只改变输入规模或 Spark 参数。
旧的 count + groupBy 结果仅作为历史对照，不再作为 Issue #5 的正式结果。

跑法：
    .venv\\Scripts\\python.exe src\\05_scale_test.py --help
    .venv\\Scripts\\python.exe src\\05_scale_test.py --mode all --physical-shards

产出：
    results/<tag>_pagerank_scale_local1.csv
    results/<tag>_pagerank_scale_local4.csv
    results/<tag>_pagerank_scale_localall.csv
    results/<tag>_pagerank_shuffle.csv
    results/<tag>_pagerank_scale_summary.json
    figures/<tag>_pagerank_scale.png
    figures/<tag>_pagerank_shuffle.png

说明：
    - 每个规模重复至少 3 次，保留 3 次原始耗时；
    - 脚本统一计算中位数、标准差、IQR，不手工挑最快一次；
    - Spark 启动、图准备和 PageRank 计算时间分别记录；
    - local[*] 是单机多核，不是分布式集群。
"""
import argparse
import gc
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_session import TMP_DIR, get_spark  # noqa: E402
from common import PARQUET, PROJECT_ROOT, RESULTS, load_edges, save_json  # noqa: E402
import plot_style as ps  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402


MIN_REPEATS = 3
DEFAULT_SCALE_FRACS = "0.05,0.1,0.25,0.5,1.0"
DEFAULT_SHUFFLE_PARTITIONS = "8,32,128,400"
CKPT_ROOT = TMP_DIR / "pagerank-benchmark-ckpt"


def master_slug(master):
    """把 Spark master 转成稳定的结果文件后缀。"""
    if master == "local[*]":
        return "localall"
    match = re.fullmatch(r"local\[(\d+)\]", master)
    if match:
        return "local%s" % match.group(1)
    return re.sub(r"[^a-z0-9]+", "", master.lower())


def master_parallelism(master):
    """返回 master 声明的本地并行度；local[*] 记录可用逻辑核数。"""
    if master == "local[*]":
        return int(os.cpu_count() or 0)
    match = re.fullmatch(r"local\[(\d+)\]", master)
    return int(match.group(1)) if match else None


def summarize_seconds(values):
    """用同一组原始耗时计算中位数、总体标准差与 IQR。"""
    numbers = np.asarray([float(value) for value in values], dtype=float)
    if numbers.size == 0:
        raise ValueError("至少需要一次耗时记录")
    median = float(np.median(numbers))
    std = float(np.std(numbers, ddof=0))
    q1, q3 = np.percentile(numbers, [25, 75])
    return {
        "raw_seconds": [round(float(value), 2) for value in numbers],
        "median_seconds": round(median, 2),
        "std_seconds": round(std, 2),
        "iqr_seconds": round(float(q3 - q1), 2),
    }


def validate_repeats(frame, group_columns, min_repeats=MIN_REPEATS):
    """要求每个实验规模都有足够的原始运行记录。"""
    counts = frame.groupby(group_columns, dropna=False).size()
    insufficient = {
        str(key): int(value)
        for key, value in counts.items()
        if int(value) < min_repeats
    }
    if insufficient:
        raise ValueError(
            "以下实验组重复次数不足 %d：%s" % (min_repeats, insufficient)
        )
    return counts


def load_fraction_edges(spark, tag, frac, physical_shards, bucket_count):
    """返回指定比例的边表；物理分片模式只读入选中的分片。"""
    frac = float(frac)
    if frac <= 0 or frac > 1:
        raise ValueError("frac 必须在 (0, 1] 内")
    if physical_shards:
        return load_physical_fraction(
            spark, shard_root(tag), frac, bucket_count
        )
    edges = load_edges(spark, tag)
    if frac < 1.0:
        k = max(1, int(round(frac * 1000)))
        edges = edges.filter(
            F.pmod(F.hash(F.concat_ws("#", F.col("src"), F.col("dst"))), 1000)
            < k
        )
    return edges


def prepare_graph(spark, tag, frac, physical_shards, bucket_count):
    """读取并缓存边与顶点；返回 (edges, vertices, 统计, 准备耗时)。"""
    started = time.perf_counter()
    edges = load_fraction_edges(
        spark, tag, frac, physical_shards, bucket_count
    ).cache()
    edge_count = int(edges.count())
    vertices = (
        edges.select(F.col("src").alias("id"))
        .union(edges.select(F.col("dst").alias("id")))
        .distinct()
        .cache()
    )
    node_count = int(vertices.count())
    elapsed = time.perf_counter() - started
    return edges, vertices, edge_count, node_count, elapsed


def run_pagerank_once(vertices, edges, node_count, max_iter, reset_probability):
    """执行一次固定迭代次数的 GraphFrames PageRank 并触发结果计算。"""
    from graphframes import GraphFrame

    graph = GraphFrame(vertices, edges)
    started = time.perf_counter()
    result = graph.pageRank(
        resetProbability=reset_probability,
        maxIter=max_iter,
    )
    stats = result.vertices.agg(
        F.count("*").alias("result_nodes"),
        F.sum("pagerank").alias("rank_sum"),
        F.max("pagerank").alias("max_pagerank"),
    ).collect()[0]
    elapsed = time.perf_counter() - started
    if int(stats["result_nodes"]) != node_count:
        raise RuntimeError("PageRank 返回节点数与原图不一致")
    rank_sum = float(stats["rank_sum"])
    rank_error = abs(rank_sum - node_count) / max(node_count, 1)
    if rank_error > 1e-3:
        raise RuntimeError(
            "PageRank 排名和偏差过大：%.6f" % rank_error
        )
    return elapsed, rank_sum, float(stats["max_pagerank"]), rank_error


def shard_root(tag):
    return PARQUET / tag / "_scale_buckets"


def ensure_shards(spark, tag, bucket_count):
    """把边表写成固定数量的哈希分片，供物理规模实验复用。"""
    root = shard_root(tag)
    marker = root / "_SUCCESS"
    existing = list(root.glob("_scale_bucket=*")) if root.exists() else []
    if marker.exists() and len(existing) == bucket_count:
        print("复用物理分片：%s" % root)
        return root

    print("构建 %d 个物理分片：%s" % (bucket_count, root))
    edges = load_edges(spark, tag)
    bucketed = edges.withColumn(
        "_scale_bucket",
        F.pmod(F.hash(F.concat_ws("#", F.col("src"), F.col("dst"))), bucket_count),
    )
    (
        bucketed
        .repartition(bucket_count, "_scale_bucket")
        .write
        .mode("overwrite")
        .partitionBy("_scale_bucket")
        .parquet(str(root))
    )
    return root


def load_physical_fraction(spark, root, frac, bucket_count):
    """只读入选中的分片目录，使物理 I/O 与目标比例同步变化。"""
    n_buckets = max(1, min(bucket_count, int(round(frac * bucket_count))))
    if n_buckets == bucket_count:
        path = str(root)
        frame = spark.read.parquet(path)
    else:
        paths = [root / ("_scale_bucket=%d" % bucket) for bucket in range(n_buckets)]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError("物理分片不完整：" + ", ".join(missing[:3]))
        frame = spark.read.parquet(*[str(item) for item in paths])

    return frame.selectExpr("cast(src as long) as src", "cast(dst as long) as dst")


RUN_COLUMNS = [
    "experiment", "dataset", "scope", "master", "parallelism",
    "shuffle_partitions", "max_iter", "reset_probability", "driver_memory",
    "frac", "edges", "nodes", "run", "startup_seconds",
    "prepare_seconds", "seconds", "edges_per_sec", "rank_sum",
    "max_pagerank", "rank_sum_error", "spark_version", "python_version",
]


def _write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("没有可写出的实验结果")
    for column in RUN_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame[RUN_COLUMNS].to_csv(path, index=False, encoding="utf-8-sig")
    print("  已写出 %s（%d 行）" % (path, len(frame)))
    return path


def _scale_path(tag, master):
    return RESULTS / ("%s_pagerank_scale_%s.csv" % (tag, master_slug(master)))


def _shuffle_path(tag):
    return RESULTS / ("%s_pagerank_shuffle.csv" % tag)


def _parallel_path(tag):
    return RESULTS / ("%s_pagerank_parallel.csv" % tag)


def _summary_path(tag):
    return RESULTS / ("%s_pagerank_scale_summary.json" % tag)


def run_scale_experiment(args, output_file=None):
    """在一个 Spark 会话内执行 PageRank 规模实验并保留全部原始耗时。"""
    tag = args.dataset
    fracs = [float(value) for value in args.fracs.split(",") if value.strip()]
    if not fracs:
        raise ValueError("--fracs 不能为空")
    if args.repeats < 1:
        raise ValueError("--repeats 至少为 1")
    if len(fracs) > 1:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        frames = []
        with tempfile.TemporaryDirectory(
            prefix="pagerank-scale-", dir=str(TMP_DIR)
        ) as temp_dir:
            for frac in fracs:
                frac_file = Path(temp_dir) / ("frac_%s.csv" % frac)
                command = _child_command(
                    args,
                    "scale",
                    args.master,
                    str(frac),
                    args.partitions,
                    output_file=frac_file,
                )
                subprocess.run(command, check=True)
                frames.append(pd.read_csv(frac_file, encoding="utf-8-sig"))
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(
            ["frac", "run"], kind="stable"
        ).reset_index(drop=True)
        output = Path(output_file) if output_file else _scale_path(tag, args.master)
        return _write_rows(combined.to_dict(orient="records"), output)

    t_session = time.perf_counter()
    spark = get_spark(
        "05_pagerank_%s_%s" % (tag, master_slug(args.master)),
        master=args.master,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.partitions,
        with_graphframes=True,
    )
    startup_seconds = time.perf_counter() - t_session
    shutil.rmtree(CKPT_ROOT, ignore_errors=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    spark.sparkContext.setCheckpointDir(str(CKPT_ROOT))

    rows = []
    try:
        if args.physical_shards:
            ensure_shards(spark, tag, args.bucket_count)
        parallelism = int(spark.sparkContext.defaultParallelism)
        for frac in fracs:
            edges, vertices, edge_count, node_count, prepare_seconds = (
                prepare_graph(
                    spark,
                    tag,
                    frac,
                    args.physical_shards,
                    args.bucket_count,
                )
            )
            print(
                "  开始 frac=%s：%d 节点 / %d 边，准备 %.2f 秒"
                % (frac, node_count, edge_count, prepare_seconds)
            )
            for run_no in range(1, args.repeats + 1):
                gc.collect()
                seconds, rank_sum, max_rank, rank_error = run_pagerank_once(
                    vertices,
                    edges,
                    node_count,
                    args.max_iter,
                    args.reset_probability,
                )
                rows.append({
                    "experiment": "scale",
                    "dataset": tag,
                    "scope": "full" if frac >= 1.0 else "sample",
                    "master": args.master,
                    "parallelism": parallelism,
                    "shuffle_partitions": int(args.partitions),
                    "max_iter": int(args.max_iter),
                    "reset_probability": float(args.reset_probability),
                    "driver_memory": args.driver_memory,
                    "frac": frac,
                    "edges": edge_count,
                    "nodes": node_count,
                    "run": run_no,
                    "startup_seconds": round(startup_seconds, 2),
                    "prepare_seconds": round(prepare_seconds, 2),
                    "seconds": round(seconds, 2),
                    "edges_per_sec": (
                        int(edge_count / seconds) if seconds > 0 else None
                    ),
                    "rank_sum": round(rank_sum, 6),
                    "max_pagerank": round(max_rank, 8),
                    "rank_sum_error": round(rank_error, 10),
                    "spark_version": spark.version,
                    "python_version": platform.python_version(),
                })
                print(
                    "    第 %d/%d 次 PageRank：%.2f 秒，排名和误差 %.2e"
                    % (run_no, args.repeats, seconds, rank_error)
                )
            edges.unpersist()
            vertices.unpersist()
            spark.catalog.clearCache()
            gc.collect()
    finally:
        spark.stop()
        shutil.rmtree(CKPT_ROOT, ignore_errors=True)

    output = Path(output_file) if output_file else _scale_path(tag, args.master)
    return _write_rows(rows, output)


def _child_command(args, mode, master, fracs, partitions, output_file=None):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode", mode,
        "--dataset", args.dataset,
        "--master", master,
        "--fracs", str(fracs),
        "--repeats", str(args.repeats),
        "--partitions", str(partitions),
        "--max-iter", str(args.max_iter),
        "--reset-probability", str(args.reset_probability),
        "--driver-memory", args.driver_memory,
    ]
    if args.physical_shards:
        command.extend([
            "--physical-shards",
            "--bucket-count", str(args.bucket_count),
        ])
    if output_file is not None:
        command.extend(["--output-file", str(output_file)])
    return command


def run_shuffle_experiment(args):
    """每个 shuffle 分区数使用独立 Spark 进程，合并为一张调参表。"""
    partition_values = [
        int(value) for value in args.shuffle_partitions.split(",") if value.strip()
    ]
    if not partition_values:
        raise ValueError("--shuffle-partitions 不能为空")
    frames = []
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pagerank-shuffle-", dir=str(TMP_DIR)
    ) as temp_dir:
        for partitions in partition_values:
            print("\n===== shuffle.partitions=%d =====" % partitions)
            temp_file = Path(temp_dir) / ("partitions_%d.csv" % partitions)
            command = _child_command(
                args,
                "scale",
                args.master,
                str(args.shuffle_frac),
                partitions,
                output_file=temp_file,
            )
            subprocess.run(command, check=True)
            frame = pd.read_csv(temp_file, encoding="utf-8-sig")
            frame["experiment"] = "shuffle"
            frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["shuffle_partitions", "run"], kind="stable"
    ).reset_index(drop=True)
    output = _shuffle_path(args.dataset)
    combined = _write_rows(combined.to_dict(orient="records"), output)
    return output


def _aggregate_group(group):
    timing = summarize_seconds(group["seconds"].tolist())
    median_seconds = timing["median_seconds"]
    edges = int(group["edges"].iloc[0])
    return {
        "nodes": int(group["nodes"].iloc[0]),
        "edges": edges,
        "repeats": int(len(group)),
        "startup_seconds": float(group["startup_seconds"].iloc[0]),
        "prepare_seconds": float(group["prepare_seconds"].iloc[0]),
        "median_seconds": median_seconds,
        "std_seconds": timing["std_seconds"],
        "iqr_seconds": timing["iqr_seconds"],
        "raw_seconds": timing["raw_seconds"],
        "edges_per_sec": int(edges / median_seconds) if median_seconds > 0 else None,
    }


def build_benchmark_summary(args):
    """从原始 CSV 重新计算统计量、并行效率、吞吐峰值并生成图。"""
    tag = args.dataset
    scale_files = {
        "local[1]": _scale_path(tag, "local[1]"),
        "local[4]": _scale_path(tag, "local[4]"),
        "local[*]": _scale_path(tag, "local[*]"),
    }
    shuffle_file = _shuffle_path(tag)
    parallel_file = _parallel_path(tag)
    missing = [
        str(path)
        for path in list(scale_files.values()) + [shuffle_file, parallel_file]
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("缺少性能实验 CSV：%s" % missing)

    scale_frames = {
        master: pd.read_csv(path, encoding="utf-8-sig")
        for master, path in scale_files.items()
    }
    shuffle_frame = pd.read_csv(shuffle_file, encoding="utf-8-sig")
    parallel_frame = pd.read_csv(parallel_file, encoding="utf-8-sig")
    for master, frame in scale_frames.items():
        validate_repeats(frame, ["frac"], args.repeats)
    validate_repeats(
        parallel_frame,
        ["master", "frac", "shuffle_partitions"],
        args.repeats,
    )
    validate_repeats(shuffle_frame, ["shuffle_partitions"], args.repeats)

    localall = scale_frames["local[*]"]
    scale_rows = []
    for frac, group in localall.groupby("frac", sort=True):
        item = {
            "frac": float(frac),
            "scope": "full" if float(frac) >= 1.0 else "sample",
        }
        item.update(_aggregate_group(group))
        scale_rows.append(item)

    parallel_rows = []
    for master in ("local[1]", "local[4]", "local[*]"):
        match = parallel_frame[parallel_frame["master"] == master]
        if match.empty:
            raise ValueError("%s 缺少并行度实验记录" % master)
        item = {
            "master": master,
            "parallelism": int(match["parallelism"].iloc[0]),
            "frac": float(match["frac"].iloc[0]),
            "shuffle_partitions": int(match["shuffle_partitions"].iloc[0]),
        }
        item.update(_aggregate_group(match))
        parallel_rows.append(item)
    baseline = next(
        item for item in parallel_rows if item["master"] == "local[1]"
    )["median_seconds"]
    baseline = max(float(baseline), 0.01)
    for item in parallel_rows:
        speedup = round(baseline / max(item["median_seconds"], 0.01), 6)
        item["speedup_vs_local1"] = speedup
        item["parallel_efficiency"] = round(
            speedup / item["parallelism"], 6
        ) if item["parallelism"] else None

    shuffle_rows = []
    for partitions, group in shuffle_frame.groupby(
        "shuffle_partitions", sort=True
    ):
        item = {
            "shuffle_partitions": int(partitions),
            "master": str(group["master"].iloc[0]),
            "frac": float(group["frac"].iloc[0]),
        }
        item.update(_aggregate_group(group))
        shuffle_rows.append(item)
    best_shuffle = min(
        shuffle_rows,
        key=lambda item: (item["median_seconds"], item["shuffle_partitions"]),
    )

    first, last = scale_rows[0], scale_rows[-1]
    edge_growth = last["edges"] / max(first["edges"], 1)
    time_growth = last["median_seconds"] / max(first["median_seconds"], 0.01)
    peak_throughput = max(
        scale_rows, key=lambda item: item["edges_per_sec"] or 0
    )
    saturation_threshold = 0.9 * float(peak_throughput["edges_per_sec"])
    # 只有峰值出现在区间中部且后续吞吐仍接近峰值时，才认为观察到了平台。
    # 若峰值就在最后一个测试规模，说明吞吐仍在上升，不能把测试终点称为饱和点。
    saturation_point = None
    if peak_throughput is not scale_rows[-1]:
        saturation_point = next(
            (
                item for item in scale_rows
                if (item["edges_per_sec"] or 0) >= saturation_threshold
            ),
            None,
        )

    local1 = next(item for item in parallel_rows if item["master"] == "local[1]")
    local4 = next(item for item in parallel_rows if item["master"] == "local[4]")
    localall = next(item for item in parallel_rows if item["master"] == "local[*]")
    local4_wins = local4["median_seconds"] < local1["median_seconds"]
    crossover = (
        "在 %.0f%% 负载（%d 条边）时 local[4] 已快于 local[1]，交叉点不高于该规模"
        % (args.parallel_frac * 100, local1["edges"])
        if local4_wins
        else "在 %.0f%% 负载（%d 条边）时 local[4] 尚未快于 local[1]，交叉点高于该规模"
        % (args.parallel_frac * 100, local1["edges"])
    )

    logical_cpus = int(os.cpu_count() or 0)
    local_star_parallelism = int(
        next(item for item in parallel_rows if item["master"] == "local[*]")[
            "parallelism"
        ]
    )
    affinity_note = (
        "local[*] 是单机多核，不是真实分布式集群；本次进程受 CPU 亲和性限制，"
        "实际并行度为 %d（系统逻辑 CPU 为 %d）。"
        % (local_star_parallelism, logical_cpus)
        if local_star_parallelism < logical_cpus
        else "local[*] 是单机多核，不是真实分布式集群；"
        "上述边界只适用于本机资源和当前参数。"
    )

    conclusions = [
        "数据从 %d 条边增至 %d 条边（%.2f 倍），PageRank 中位耗时从 %.2f 秒"
        " 增至 %.2f 秒（%.2f 倍）。"
        % (
            first["edges"], last["edges"], edge_growth,
            first["median_seconds"], last["median_seconds"], time_growth,
        ),
        "固定 %.0f%% 负载下，local[1]/local[4]/local[*] 中位耗时分别为"
        " %.2f/%.2f/%.2f 秒；local[4] 加速 %.2f 倍、效率 %.2f，"
        "local[*] 加速 %.2f 倍、效率 %.2f。"
        % (
            args.parallel_frac * 100,
            local1["median_seconds"], local4["median_seconds"],
            localall["median_seconds"],
            local4["speedup_vs_local1"], local4["parallel_efficiency"],
            localall["speedup_vs_local1"], localall["parallel_efficiency"],
        ),
        "最优 shuffle.partitions 为 %d，中位耗时 %.2f 秒。"
        % (best_shuffle["shuffle_partitions"], best_shuffle["median_seconds"]),
        (
            "吞吐在 %d 条边（%.0f%%）达到区间峰值 %.0f 条/秒，"
            "可视为已进入吞吐平台。"
            % (
                saturation_point["edges"],
                saturation_point["frac"] * 100,
                saturation_point["edges_per_sec"],
            )
            if saturation_point
            else "测试区间内吞吐仍随规模上升，尚未观察到饱和平台；"
            "当前区间峰值出现在 %d 条边（%.0f%%），为 %.0f 条/秒。"
            % (
                peak_throughput["edges"],
                peak_throughput["frac"] * 100,
                peak_throughput["edges_per_sec"],
            )
        ),
        crossover + "。",
        affinity_note,
    ]

    summary = {
        "dataset": tag,
        "workload": "graphframes_page_rank",
        "scope": "mixed_full_and_physical_samples",
        "parameters": {
            "repeats": int(args.repeats),
            "max_iter": int(args.max_iter),
            "reset_probability": float(args.reset_probability),
            "driver_memory": args.driver_memory,
            "physical_shards": bool(args.physical_shards),
            "bucket_count": int(args.bucket_count),
            "scale_fracs": [item["frac"] for item in scale_rows],
            "scale_partitions": int(args.partitions),
            "parallel_frac": float(args.parallel_frac),
            "parallel_partitions": int(args.parallel_partitions),
            "shuffle_frac": float(args.shuffle_frac),
            "shuffle_partitions": [
                item["shuffle_partitions"] for item in shuffle_rows
            ],
        },
        "machine": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "logical_cpus": logical_cpus,
            "local_star_effective_parallelism": local_star_parallelism,
            "spark_master_scope": "single_machine_multi_core",
            "driver_memory": args.driver_memory,
            "note": "local[*] 是单机多核，不代表真实分布式集群",
        },
        "scale": scale_rows,
        "parallel": parallel_rows,
        "shuffle": shuffle_rows,
        "scale_growth": {
            "edge_ratio": round(edge_growth, 6),
            "time_ratio": round(time_growth, 6),
            "peak_edges_per_sec": peak_throughput["edges_per_sec"],
            "peak_frac": peak_throughput["frac"],
            "peak_edges": peak_throughput["edges"],
            "saturation_observed": saturation_point is not None,
            "saturation_frac": (
                saturation_point["frac"] if saturation_point else None
            ),
            "saturation_edges": (
                saturation_point["edges"] if saturation_point else None
            ),
        },
        "best_shuffle_partitions": best_shuffle["shuffle_partitions"],
        "best_parallel_master": min(
            parallel_rows, key=lambda item: item["median_seconds"]
        )["master"],
        "conclusions": conclusions,
    }
    save_json(summary, "%s_pagerank_scale_summary" % tag)
    plot_benchmark(summary, tag)
    return summary


def plot_benchmark(summary, tag):
    """生成规模-耗时图与 shuffle 调参图。"""
    ps.setup()
    import matplotlib.pyplot as plt

    scale_rows = summary["scale"]
    edges = [item["edges"] for item in scale_rows]
    medians = [item["median_seconds"] for item in scale_rows]
    stds = [item["std_seconds"] for item in scale_rows]
    fig, ax = plt.subplots()
    ax.errorbar(
        edges, medians, yerr=stds, fmt="o-", capsize=4,
        color=ps.COLORS[0], label="local[*] 中位耗时",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("处理边数")
    ax.set_ylabel("PageRank 耗时（秒）")
    ax.set_title(
        "%s PageRank 规模-耗时（local[*]，%d 次迭代）"
        % (tag, summary["parameters"]["max_iter"])
    )
    ax.legend()
    ps.savefig(fig, "%s_pagerank_scale.png" % tag)

    shuffle_rows = summary["shuffle"]
    labels = [str(item["shuffle_partitions"]) for item in shuffle_rows]
    positions = np.arange(len(labels))
    values = [item["median_seconds"] for item in shuffle_rows]
    errors = [item["std_seconds"] for item in shuffle_rows]
    colors = [
        ps.COLORS[1]
        if item["shuffle_partitions"] == summary["best_shuffle_partitions"]
        else ps.COLORS[0]
        for item in shuffle_rows
    ]
    fig, ax = plt.subplots()
    ax.bar(
        positions, values, yerr=errors, capsize=4,
        color=colors, alpha=0.88,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("spark.sql.shuffle.partitions")
    ax.set_ylabel("PageRank 中位耗时（秒）")
    ax.set_title(
        "%s shuffle 分区调参（最优=%d）"
        % (tag, summary["best_shuffle_partitions"])
    )
    ps.savefig(fig, "%s_pagerank_shuffle.png" % tag)


def run_all_experiments(args):
    """按 Issue #5 完整流程依次运行全部实验并汇总。"""
    if args.repeats < MIN_REPEATS:
        raise ValueError("完整实验 --repeats 必须不少于 3")
    print("\n===== 1/4 local[1] 并行基线 =====")
    subprocess.run(
        _child_command(
            args, "scale", "local[1]", str(args.parallel_frac),
            args.parallel_partitions,
        ),
        check=True,
    )
    print("\n===== 2/4 local[4] 并行对比 =====")
    subprocess.run(
        _child_command(
            args, "scale", "local[4]", str(args.parallel_frac),
            args.parallel_partitions,
        ),
        check=True,
    )
    print("\n===== 3/4 local[*] 规模曲线 =====")
    subprocess.run(
        _child_command(
            args, "scale", "local[*]", args.fracs, args.partitions
        ),
        check=True,
    )
    print("\n===== 并行实验：local[*] 补齐 =====")
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pagerank-parallel-", dir=str(TMP_DIR)
    ) as temp_dir:
        localall_parallel_file = Path(temp_dir) / "localall_parallel.csv"
        subprocess.run(
            _child_command(
                args, "scale", "local[*]", str(args.parallel_frac),
                args.parallel_partitions, output_file=localall_parallel_file,
            ),
            check=True,
        )
        frames = [
            pd.read_csv(_scale_path(args.dataset, "local[1]"), encoding="utf-8-sig"),
            pd.read_csv(_scale_path(args.dataset, "local[4]"), encoding="utf-8-sig"),
            pd.read_csv(localall_parallel_file, encoding="utf-8-sig"),
        ]
    parallel = pd.concat(frames, ignore_index=True)
    parallel["experiment"] = "parallel"
    _write_rows(parallel.to_dict(orient="records"), _parallel_path(args.dataset))
    print("\n===== 4/5 shuffle 分区调参 =====")
    shuffle_command = _child_command(
        args, "shuffle", "local[*]", str(args.shuffle_frac), args.partitions
    )
    subprocess.run(shuffle_command, check=True)
    print("\n===== 5/5 汇总与绘图 =====")
    summary = build_benchmark_summary(args)
    print("\n".join("  - " + text for text in summary["conclusions"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["all", "scale", "shuffle", "summarize"],
        default="all",
        help="all=完整套件，scale=单一 master 规模实验，shuffle=调参，summarize=汇总",
    )
    ap.add_argument("--dataset", default="livejournal")
    ap.add_argument("--fracs", default=DEFAULT_SCALE_FRACS)
    ap.add_argument("--parallel-frac", type=float, default=0.01)
    ap.add_argument("--shuffle-frac", type=float, default=0.1)
    ap.add_argument(
        "--shuffle-partitions",
        default=DEFAULT_SHUFFLE_PARTITIONS,
        help="shuffle 调参扫描的分区数列表",
    )
    ap.add_argument("--repeats", type=int, default=MIN_REPEATS)
    ap.add_argument(
        "--max-iter",
        type=int,
        default=1,
        help="PageRank 固定迭代次数",
    )
    ap.add_argument("--reset-probability", type=float, default=0.15)
    ap.add_argument("--master", default="local[*]", help="如 local[1] / local[4] / local[8]")
    ap.add_argument("--driver-memory", default="6g")
    ap.add_argument(
        "--partitions",
        type=int,
        default=128,
        help="规模实验使用的 spark.sql.shuffle.partitions",
    )
    ap.add_argument(
        "--parallel-partitions",
        type=int,
        default=32,
        help="local[1]/local[4]/local[*] 并行度对照使用的 shuffle 分区数",
    )
    ap.add_argument(
        "--physical-shards",
        action="store_true",
        help="按物理分片读取不同比例数据，避免每次扫描全表后过滤",
    )
    ap.add_argument("--bucket-count", type=int, default=100)
    ap.add_argument("--output-file", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.repeats < 1:
        raise SystemExit("--repeats 必须大于 0")
    if args.max_iter <= 0:
        raise SystemExit("--max-iter 必须大于 0")
    if not 0 < args.reset_probability < 1:
        raise SystemExit("--reset-probability 必须在 (0, 1) 内")

    if args.mode == "all":
        run_all_experiments(args)
    elif args.mode == "scale":
        run_scale_experiment(args, args.output_file)
    elif args.mode == "shuffle":
        run_shuffle_experiment(args)
    else:
        summary = build_benchmark_summary(args)
        print("\n".join("  - " + text for text in summary["conclusions"]))


if __name__ == "__main__":
    main()
