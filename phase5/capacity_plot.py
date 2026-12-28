"""Plot from capacity tables. Run from output/AdaMCF_phase5."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

root = Path("capacity")


def read(k):
    with (root / (k + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a0b8c0",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "text.color": "#173450",
        "font.size": 11,
    }
)
blue, green, orange = "#29659c", "#12816e", "#be522d"
cmap = LinearSegmentedColormap.from_list(
    "capacity", ["#f9e7d3", "#b0d9d3", "#136d79", "#173954"]
)
fig, (ax, b) = plt.subplots(
    1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [2.6, 1]}, layout="constrained"
)
with (root / "layer_period.csv").open(encoding="utf-8-sig") as f:
    v = np.array(
        [int(r["after"]) for r in csv.DictReader(f) if r["layer"].startswith("S1_B")]
    ).reshape(30, 100, 18)
v = np.column_stack([np.full(18, 16), v.mean(0).T])
im = ax.imshow(v[:, :45], aspect="auto", cmap=cmap, vmin=1, vmax=16)
ax.set(
    yticks=range(18),
    yticklabels=[f"B{i:02d}" for i in range(1, 19)],
    xticks=[0, 5, 10, 15, 20, 25, 30, 35, 39, 44],
    xlabel="已完成剪枝周期",
    title="第一残差阶段的块内剩余宽度（30 次运行均值）",
)
for j in [30, 39]:
    ax.axvline(j + 0.5, c="white", lw=1.3, ls="--")
for i in range(18):
    ax.text(42, i, f"{v[i, 42]:g}", ha="center", va="center", fontsize=9)
fig.colorbar(
    im,
    ax=ax,
    orientation="horizontal",
    shrink=0.65,
    ticks=[1, 4, 8, 12, 16],
    pad=0.07,
    label="剩余通道数",
)
live = [
    16 - int(r["silent"])
    for r in read("activity_0")
    if r["t"] == "-1" and r["stage"] == "1" and r["block"] != "S1x16"
]
b.barh(range(18), live, color=green)
b.set(
    ylim=(17.5, -0.5),
    yticks=[],
    xlim=(0, 8),
    xlabel="至少激活一次的通道数",
    title="原始预训练模型",
)
for i, n in enumerate(live):
    b.text(n + 0.15, i, str(n), va="center")
fig.savefig(root / "formation.png", dpi=160)
tbl = read("conditioned_mean")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
for ax, k, title in zip(
    axes, ["all", "live"], ["全部可选块内通道", "仅保留有激活的通道后重新排名"]
):
    names = ["L1", "RMS", "Cos", "Fisher", "GW", "mix"]
    m = np.array(
        [[float(r[l]) for l in names] for r in tbl if r["kind"] == k and r["t"] == "0"]
    )
    ax.imshow(m, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    ax.set(
        xticks=range(6),
        xticklabels=names[:-1] + ["融合"],
        yticks=range(3),
        yticklabels=["阶段一", "阶段二", "阶段三"],
        title=title,
    )
    for (i, j), n in np.ndenumerate(m):
        ax.text(
            j,
            i,
            f"{n:.1f}",
            ha="center",
            va="center",
            color="white" if n >= 57 else "#132e40",
            fontsize=13,
        )
fig.suptitle(
    "首个剪枝周期的平均重要性百分位    |    数值越低，越容易被删除", fontsize=14
)
fig.savefig(root / "scores.png", dpi=155)
