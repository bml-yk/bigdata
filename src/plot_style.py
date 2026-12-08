# -*- coding: utf-8 -*-
"""
plot_style.py —— 统一的绘图风格。

Windows 上 matplotlib 默认不显示中文（全是方块），这里一次性配好。
用的人只要写两行：

    from plot_style import setup, savefig
    setup()
    savefig(fig, "livejournal_degree_dist.png")
"""
import matplotlib

matplotlib.use("Agg")  # 不弹窗，直接存文件，避免在服务器/无桌面环境报错

import matplotlib.pyplot as plt  # noqa: E402
from pathlib import Path  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# 全组统一配色，四张图放一起不会打架
COLORS = ["#2E5EAA", "#E0783C", "#4C9F70", "#B5485A", "#7A6BA8", "#8C8C8C"]

# 中文字体优先级：微软雅黑 → 黑体 → 降级
FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]


def setup():
    """在画任何图之前调用一次。"""
    plt.rcParams.update({
        "font.sans-serif": FONTS,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,      # 负号正常显示
        "figure.figsize": (8, 5),         # 统一画布
        "figure.dpi": 120,
        "savefig.dpi": 300,               # 报告用的清晰度
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.frameon": False,
    })


def savefig(fig, name):
    """保存到 figures/ 下。name 要带扩展名，比如 xxx.png"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print("  已保存图 %s" % path)
    return path


def loglog_scatter(x, y, xlabel, ylabel, title, name, color=0):
    """双对数散点图，度分布这类长尾数据专用。"""
    setup()
    fig, ax = plt.subplots()
    ax.scatter(x, y, s=12, alpha=0.6, color=COLORS[color], edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return savefig(fig, name)