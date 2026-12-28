"""Build the local distribution summaries from frozen exports under results/."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d = Path("results")


def rows(n):
    with (d / (n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(n, t):
    with (d / (n + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=t[0])
        w.writeheader()
        w.writerows(t)


def col(t, k):
    return np.array([float(r[k]) for r in t])


t = []
blocks = []
dist = []
heat = []
for label in [
    "best",
    "last",
    "r56",
    "c10",
    "old10",
    "snap10",
    "snap30",
    "snap60",
    "snap90",
    "snap120",
    "candidate",
]:
    meta = json.loads((d / (label + ".json")).read_text())
    c = rows(label + "_channels")
    for r in rows(label + "_metrics"):
        t.append(
            {
                **r,
                **{
                    k: meta[k]
                    for k in [
                        "epoch",
                        "best",
                        "num_batches",
                        "pruned",
                        "period",
                        "sha",
                        "path",
                    ]
                },
            }
        )
        u = [v for v in c if v["split"] == r["split"]]
        for j in [1, 2, 3]:
            stage = [v for v in u if v["stage"] == str(j)]
            assert len(stage) == int(r[f"s{j}"]) and col(
                stage, "inactive"
            ).sum() == int(r[f"off{j}"])
            for b in sorted({int(v["block"]) for v in stage}):
                block = [v for v in stage if v["block"] == str(b)]
                blocks.append(
                    {
                        "label": label,
                        "split": r["split"],
                        "stage": j,
                        "block": b,
                        "n": len(block),
                        "active": int(sum(col(block, "positive") > 0)),
                        "median_w": np.median(col(block, "w")),
                        "median_gamma": np.median(abs(col(block, "gamma"))),
                        "median_beta": np.median(col(block, "beta")),
                        "median_var": np.median(col(block, "var")),
                        "mean_positive": col(block, "positive").mean(),
                    }
                )
            for group, g in [
                ("all", stage),
                ("active", [v for v in stage if v["inactive"] == "0"]),
                ("silent", [v for v in stage if v["inactive"] == "1"]),
            ]:
                if not g:
                    continue
                for field in [
                    "w",
                    "outgoing",
                    "gamma",
                    "beta",
                    "mu",
                    "var",
                    "gain",
                    "offset",
                    "input_rms",
                    "bn_no_beta",
                    "bn_max",
                    "positive",
                    "relu_rms",
                ]:
                    v = col(g, field)
                    dist.append(
                        {
                            "label": label,
                            "split": r["split"],
                            "stage": j,
                            "group": group,
                            "field": field,
                            "n": len(g),
                            "below_1em6": int(sum(abs(v) < 1e-6)),
                            "zero": int(sum(v == 0)),
                            "negative": int(sum(v < 0)),
                            "low": v.min(),
                            "p10": np.percentile(v, 10),
                            "median": np.median(v),
                            "p90": np.percentile(v, 90),
                            "high": v.max(),
                            "median_abs": np.median(abs(v)),
                        }
                    )
save("compare", t)
save("blocks", blocks)
save("distribution", dist)
s = rows("best_channels")
ids = [
    [
        (r["block"], r["channel"])
        for r in s
        if r["split"] == k and r["stage"] == "1" and r["inactive"] == "1"
    ]
    for k in ["val", "train", "test"]
]
assert ids[0] == ids[1] == ids[2] and len(ids[0]) == 277
assert all((r["inactive"] == "1") == (r["equal"] == "1") for r in rows("decay_check"))
events = rows("pretrain_events")
assert len(events) == 200 and np.argmax(col(events, "Test/Acc")) == 198
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#acbfca",
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "font.size": 10,
        "text.color": "#173450",
    }
)
fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 6.5),
    layout="constrained",
    gridspec_kw={"height_ratios": [1, 1.25]},
)
ax = axes[0]
for name in ["best", "last", "c10", "old10", "r56"]:
    v = [
        r["active"]
        for r in blocks
        if r["label"] == name and r["split"] == "val" and r["stage"] == 1
    ]
    heat.append(v + [np.nan] * (18 - len(v)))
ax.imshow(heat, aspect="auto", cmap="GnBu", vmin=0, vmax=16)
for j, z in enumerate(heat):
    for i, v in enumerate(z):
        if np.isfinite(v):
            ax.text(
                i,
                j,
                str(int(v)),
                ha="center",
                va="center",
                color="white" if v >= 11 else "#143953",
            )
ax.set(
    yticks=range(5),
    yticklabels=[
        "110 / C100  第199轮",
        "110 / C100  第200轮",
        "110 / C10  best",
        "110 / C10  .th",
        "56 / C100  best",
    ],
    xticks=range(18),
    xticklabels=[f"B{i + 1:02d}" for i in range(18)],
    title="第一阶段各块的活跃通道数（每块 16 条，相同 2,500 张输入）",
)
ax = axes[1]
z = [v for v in s if v["split"] == "test" and v["stage"] == "1"]
for flag, c, key in [("1", "#b84322", "未激活（277）"), ("0", "#00776a", "活跃（11）")]:
    g = [v for v in z if v["inactive"] == flag]
    ax.scatter(col(g, "w"), abs(col(g, "gamma")), s=25, c=c, label=key, alpha=0.78)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="第一卷积输出核 RMS",
    ylabel="BN1 缩放系数绝对值",
    title="当前最佳权重的卷积幅值与 BN 缩放（完整测试集）",
)
ax.grid(alpha=0.16)
ax.legend(frameon=False, loc="upper left")
fig.savefig("summary.png", dpi=160)
