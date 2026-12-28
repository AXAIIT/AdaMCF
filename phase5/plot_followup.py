# Optional plots are produced from the saved audit tables.
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path("followup")


def read(name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdcbd1",
    }
)
colors = dict(zip("EFGH", ["#2b64a1", "#008a74", "#b24f2c", "#8150a2"]))
fig, axes = plt.subplots(1, 4, figsize=(16, 7), sharex=True, layout="constrained")
for ax, a in zip(axes, colors):
    rows = sorted(
        [v for v in read("tracks") if v["arm"] == a], key=lambda v: int(v["first"])
    )
    for i, v in enumerate(rows):
        ps = list(map(int, v["history"].split()))
        end = int(v["deleted"] or 100)
        ax.plot([ps[0], end], [i, i], color=colors[a], lw=1.6)
        ax.scatter(ps, [i] * len(ps), color=colors[a], s=22)
        ax.scatter(
            end,
            i,
            marker="x" if v["deleted"] else "s",
            s=42,
            color=("#d32430" if float(v["drop"]) >= 1 else "#243540")
            if v["deleted"]
            else "#009868",
        )
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[v["seed"] + " / " + v["id"] for v in rows],
        ylim=(17, -1),
        xlim=(0, 104),
        xlabel="剪枝周期",
        title=a + "   " + str(len(rows)) + " 条轨迹",
    )
    ax.axvspan(80.5, 101, color="#f6ede4", zorder=-2)
    ax.grid(axis="x", alpha=0.17)
fig.suptitle(
    "共享组从首次保护到剪枝结束的去向     |     行标签为种子 / 组 ID\n● 保护     × 再删除（红色表示当期验证准确率下降至少 1 个百分点）     ■ 留至结束",
    fontsize=14,
)
fig.savefig(root / "tracks.png", dpi=155)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
R = [v for v in read("runs") if v["arm"] in colors]


def centered(key):
    v = np.array([float(r[key]) for r in R]).reshape(5, 4)
    return v - v.mean(axis=1, keepdims=True)


x = centered("net")
for ax, k, title in zip(axes, ["pruned", "final"], ["物理剪枝后", "微调 100 轮后"]):
    y = centered(k)
    for j, a in enumerate(colors):
        ax.scatter(x[:, j], y[:, j], label=a, color=colors[a], s=48)
        for i in range(5):
            ax.annotate(
                str(101 + i),
                (x[i, j], y[i, j]),
                xytext=(5, 3 + j * 2),
                textcoords="offset points",
                fontsize=8,
                color=colors[a],
            )
    ax.axhline(0, color="0.78", zorder=-1)
    ax.axvline(0, color="0.78", zorder=-1)
    ax.margins(0.15)
    ax.set(
        title=title + "     r = %.3f" % np.corrcoef(x.flatten(), y.flatten())[0, 1],
        xlabel="累计即时交叉熵改善相对种子均值的偏差",
        ylabel="测试准确率相对种子均值的偏差（百分点）",
    )
    ax.legend(ncol=4, loc="lower right", frameon=False)
fig.suptitle("相同种子下的即时收益和测试精度   |   数字为种子，重合点代表结果相同")
fig.savefig(root / "gain.png", dpi=155)
