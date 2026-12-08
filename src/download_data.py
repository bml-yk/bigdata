"""下载 SNAP 数据集到 data/raw。

用法：
    python src/download_data.py                 # 两个数据集都下
    python src/download_data.py --dataset facebook
    python src/download_data.py --dataset livejournal --force

说明：
- 支持断点续传：中断后重跑会从已下载的位置继续，不会从头开始。
- 已经下载完整（大小达标）的文件会跳过，除非加 --force。
- 下载完自动解压 facebook.tar.gz（里面是 10 个 ego 网络的圈子、特征文件）。
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

BASE_URL = "https://snap.stanford.edu/data"

# 文件名 -> (下载地址, 最小可接受大小, 说明)
FILES = {
    "livejournal": (
        f"{BASE_URL}/soc-LiveJournal1.txt.gz",
        200 * 1024 * 1024,
        "LiveJournal 有向边表（约 247MB，6899 万条边）",
    ),
    "facebook_combined": (
        f"{BASE_URL}/facebook_combined.txt.gz",
        150 * 1024,
        "Facebook 合并边表（约 213KB，8.8 万条边）",
    ),
    "facebook_tar": (
        f"{BASE_URL}/facebook.tar.gz",
        500 * 1024,
        "Facebook 十个 ego 网络的圈子与特征（约 715KB）",
    ),
}

DATASET_FILES = {
    "facebook": ["facebook_combined", "facebook_tar"],
    "livejournal": ["livejournal"],
}


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def download(url: str, dest: Path, min_size: int, retries: int = 3) -> bool:
    """下载到 dest，支持续传。返回是否成功。"""
    if dest.exists() and dest.stat().st_size >= min_size:
        print(f"  跳过 {dest.name}（已存在 {human(dest.stat().st_size)}）")
        return True

    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
            print(f"  第 {attempt} 次尝试，从 {human(have)} 处续传")
        else:
            print(f"  第 {attempt} 次尝试，开始下载")

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                total = resp.headers.get("Content-Length")
                total = int(total) + (have if mode == "ab" else 0) if total else None
                done = have
                last_report = 0.0
                with open(dest, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last_report > 2:
                            last_report = now
                            if total:
                                pct = done / total * 100
                                print(f"    {human(done)} / {human(total)}  {pct:5.1f}%")
                            else:
                                print(f"    {human(done)}")
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            print(f"    失败：{exc}")
            if attempt < retries:
                wait = 5 * attempt
                print(f"    {wait} 秒后重试")
                time.sleep(wait)
            continue

        size = dest.stat().st_size
        if size >= min_size:
            print(f"  完成 {dest.name}（{human(size)}）")
            return True
        print(f"  文件偏小（{human(size)} < {human(min_size)}），可能没下完")
        if attempt < retries:
            time.sleep(3 * attempt)

    print(f"  下载失败：{url}")
    return False


def extract_facebook() -> None:
    tar_path = RAW / "facebook.tar.gz"
    marker = RAW / "facebook" / "facebook" / "0.circles"
    if marker.exists():
        print(f"  跳过解压（{marker.parent} 已存在）")
        return
    if not tar_path.exists():
        print("  没有 facebook.tar.gz，跳过解压")
        return
    print("  解压 facebook.tar.gz ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(RAW)
    print(f"  解压完成 -> {marker.parent}")


def verify_livejournal_gz() -> None:
    """粗查 gz 是否完整：能读出末尾一段就认为没截断。"""
    path = RAW / "soc-LiveJournal1.txt.gz"
    if not path.exists():
        return
    try:
        with gzip.open(path, "rb") as f:
            f.read(1024)
            f.seek(-1024, os.SEEK_END)
            f.read(1024)
        print("  gz 完整性检查通过")
    except (OSError, EOFError) as exc:
        print(f"  gz 可能损坏（{exc}），删除后重下：{path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 SNAP 数据集")
    ap.add_argument("--dataset", default="all", choices=["all", "facebook", "livejournal"])
    ap.add_argument("--force", action="store_true", help="已存在也重下")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    datasets = ["facebook", "livejournal"] if args.dataset == "all" else [args.dataset]

    ok_all = True
    for ds in datasets:
        print(f"\n===== {ds} =====")
        for key in DATASET_FILES[ds]:
            url, min_size, desc = FILES[key]
            print(f"  {desc}")
            dest = RAW / url.rsplit("/", 1)[-1]
            if args.force and dest.exists():
                dest.unlink()
                print("  已删除旧文件")
            ok_all &= download(url, dest, min_size)

        if ds == "facebook":
            extract_facebook()
        if ds == "livejournal":
            verify_livejournal_gz()

    print("\n===== 结果 =====")
    print("  全部就绪" if ok_all else "  有文件没下成功，重跑本脚本会续传")
    print(f"  目录：{RAW}")


if __name__ == "__main__":
    main()