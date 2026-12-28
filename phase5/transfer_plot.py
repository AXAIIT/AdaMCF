"""Frozen budget transfer and pool performance on P2."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from transfer_analysis import out


def read(name):
    with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot():
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b8c9d5",
            "font.size": 11,
            "axes.titlepad": 12,
            "text.color": "#143047",
        }
    )
    t = read("transfer")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    q = [10, 11, 53, 106, 213, 426]
    a = np.array(
        [
            [
                float(
                    next(
                        r["test_pp"]
                        for r in t
                        if r["model"] == "P2"
                        and int(r["source"]) == i
                        and int(r["target"]) == j
                    )
                )
                for j in q
            ]
            for i in q[2:]
        ]
    )
    ax = axes[0]
    ax.imshow(a, cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            f"{v:+.3f}" if v else "0",
            color="white" if abs(v) > 1.25 else "#11334b",
            ha="center",
            va="center",
            fontsize=10,
        )
    ax.set(
        xticks=range(6),
        xticklabels=q,
        yticks=range(4),
        yticklabels=q[2:],
        xlabel="实际删除组数",
        ylabel="选择权重时的组数",
        title="迁移后相对等权的测试精度变化（百分点）",
    )
    ax = axes[1]
    curve = read("prefix_curve")
    for name, color in [("P2", "#007b70"), ("P1", "#cd7428"), ("P0", "#47669f")]:
        v = np.array([int(r["mix"]) for r in curve if r["model"] == name]).reshape(
            5, 426
        )
        ax.plot(range(1, 54), v.mean(0)[:53], label=name, color=color, lw=2)
    ax.axvspan(9.5, 11.5, color="#b23e27", alpha=0.15)
    ax.set(
        xticks=[1, 10, 20, 30, 40, 53],
        xlabel="删除组数",
        ylabel="平均不同集合数",
        title="53 个非单准则候选在小预算下的区分度",
    )
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.savefig(out / "migration.png", dpi=155)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    u = read("pool_result")
    times = read("timing")
    for k, color, title in [
        ("cv8", "#90b6c8", "8"),
        ("cv12", "#5189a7", "12"),
        ("cv16", "#00816a", "16"),
        ("full", "#374d72", "58"),
    ]:
        x = [
            float(r["test_pp"])
            for r in u
            if r["mode"] == k and r["model"] == "P2" and int(r["q"]) >= 53
        ]
        axes[0].plot(range(4), x, color=color, marker="o", lw=2, label=title + " 个")
        duration = np.mean([float(r["seconds"]) for r in times if r["size"] == title])
        axes[1].barh(title, duration, color=color)
        axes[1].text(duration + 0.03, title, f"{duration:.3f}", va="center")
    axes[0].set(
        xticks=range(4),
        xticklabels=q[2:],
        xlabel="删除组数",
        ylabel="相对等权提升（百分点）",
        title="P2 留出批次测试收益",
    )
    axes[0].grid(alpha=0.17)
    axes[0].legend(frameon=False)
    axes[1].set(
        xlim=(0, 2.74),
        xlabel="平均秒数（已缓存删除集合）",
        ylabel="候选池大小",
        title="RTX 3090 实测搜索耗时，213 和 426 组",
    )
    fig.savefig(out / "pool.png", dpi=155)


if __name__ == "__main__":
    plot()
