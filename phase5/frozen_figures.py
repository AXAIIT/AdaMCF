"""Figures for the P0-P2 frozen audit."""

import csv

import matplotlib.pyplot as plt
import numpy as np


def read(n):
    with open(n + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def line(rows, m, k, metric):
    return [
        float(
            next(
                r[metric]
                for r in rows
                if r["model"] == m and r["policy"] == k and int(r["budget"]) == q
            )
        )
        for q in qs
    ]


def plot(ax, y, c, label):
    ax.plot(range(len(y)), y, "o-", lw=2, color=c, label=label, ms=5)


qs = [11, 53, 106, 213, 426]
t = read("summary")
u = read("extra_summary")
space = read("space")
colors = ["#59748b", "#db8136", "#007d76"]
models = ["P0", "P1", "P2"]
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aabcc6",
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "text.color": "#173450",
    }
)
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
for m, c in zip(models, colors):
    v = [
        float(
            next(
                r["unique"]
                for r in space
                if r["pool"] == "expanded" and r["model"] == m and int(r["budget"]) == q
            )
        )
        for q in qs
    ]
    plot(axs[0], v, c, m)
    plot(axs[1], line(t, m, "expanded", "test_gain"), c, m)
for k, c, title in [
    ("expanded", colors[2], "扩大搜索"),
    ("matched", "#65569c", "匹配共享组与 MACs"),
    ("local", colors[1], "局部扰动"),
]:
    plot(
        axs[2],
        line(
            u if k == "matched" else t,
            "P2",
            k,
            "gain" if k == "matched" else "test_gain",
        ),
        c,
        title,
    )
for ax, title in zip(
    axs,
    [
        "58 个候选中的不同删除集合数",
        "扩大搜索相对等权的测试收益",
        "P2 相对等权的测试收益",
    ],
):
    ax.set(xticks=range(5), xticklabels=qs, xlabel="一次删除的依赖组数", title=title)
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False, loc="upper left")
    if ax != axs[0]:
        ax.set_ylabel("Top-1 变化（百分点）")
        ax.axhline(0, color="#8898a6", lw=0.8)
axs[0].set_ylim(0, 73)
fig.suptitle("冻结剪枝  ·  5 个评分批次的配对均值，未微调", fontsize=15)
fig.savefig("frozen.png", dpi=155)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
names = ["L1", "RMS", "Cos", "Fisher", "GW"]
for ax, m in zip(axes, models):
    a = np.eye(5)
    for row in read("spearman"):
        if row["model"] == m and row["scope"] == "live":
            i = names.index(row["k1"])
            j = names.index(row["k2"])
            a[i, j] = a[j, i] = float(row["rho"])
    for i in range(5):
        for j in range(i):
            a[i, j] = np.mean(
                [
                    float(v["jacc"])
                    for v in read("pairwise")
                    if v["model"] == m
                    and v["budget"] == "213"
                    and v["k1"] == names[j]
                    and v["k2"] == names[i]
                ]
            )
    ax.imshow(a, vmin=-0.1, vmax=1, cmap="GnBu")
    for (i, j), x in np.ndenumerate(a):
        ax.text(
            j,
            i,
            "—" if i == j else f"{x:.2f}",
            ha="center",
            va="center",
            color="white" if x > 0.64 else "#183044",
        )
    ax.set(
        xticks=range(5), yticks=range(5), xticklabels=names, yticklabels=names, title=m
    )
fig.suptitle(
    "上三角为活跃普通组的 Spearman 相关，下三角为删除 213 组时的集合 Jaccard 相似度",
    fontsize=14,
)
fig.savefig("conflict.png", dpi=155)
