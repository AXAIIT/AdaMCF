"""Summarize the frozen evaluation CSVs and draw the layer-level comparison."""

import csv
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(file):
    with open(file + ".csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with open(file + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def col(rows, k):
    return np.array([float(r[k]) for r in rows])


labels = ["current", "mit", "img"]
layers = []
distributions = []
summary = []
heat = []
for label in labels:
    native = "alternate" if label == "img" else "test"
    channels = read(label + "_channels")
    scores = read(label + "_metrics")
    mapping = read(label + "_mapping")
    assert len({r["target"] for r in mapping}) == 668
    assert len(read(label + "_parameters")) == 668
    verify = read(label + "_verify")
    if label != "current":
        assert (
            verify[1]["sha"]
            == hashlib.sha256(Path(label + "_compatible.pth").read_bytes()).hexdigest()
        )
    native_test = [r for r in channels if r["split"] == native]
    train = [r for r in channels if r["split"] == "train_native"]
    assert len(native_test) == len(train) == 2016
    bn = {(r["layer"], int(r["channel"])): r for r in read(label + "_bn_response")}
    for r in native_test:
        b = bn[(f"layer{r['stage']}.{int(r['block']) - 1}.bn1", int(r["channel"]))]
        assert (float(b["bn_peak_positive"]) == 0) == bool(int(r["inactive"]))
    for row in scores:
        v = [r for r in channels if r["split"] == row["split"]]
        if row["split"] == native:
            assert int(verify[1]["correct"]) == round(float(row["top1"]) * 100)
            assert (
                abs(float(read(label + "_ablation")[0]["top1"]) - float(row["top1"]))
                < 1e-5
            )
        for i in (1, 2, 3):
            stage = [r for r in v if int(r["stage"]) == i]
            assert int(row[f"off{i}"]) == col(stage, "inactive").sum()
            for j in range(19):
                q = stage if not j else [r for r in stage if int(r["block"]) == j]
                p = col(q, "positive")
                z = {
                    "label": label,
                    "split": row["split"],
                    "stage": i,
                    "block": j,
                    "n": len(p),
                    "active": sum(p > 0),
                    "rare_including_zero": sum(p < 0.001),
                    "median_positive": np.median(p),
                }
                for k in [
                    "w",
                    "outgoing",
                    "gamma",
                    "beta",
                    "mu",
                    "var",
                    "gain",
                    "offset",
                    "bn_max",
                    "relu_rms",
                ]:
                    x = col(q, k)
                    z["abs_med_" + k] = np.median(abs(x))
                    if j == 0:
                        distributions.append(
                            {
                                "label": label,
                                "split": row["split"],
                                "stage": i,
                                "field": k,
                                "median_abs": np.median(abs(x)),
                                "p10": np.percentile(x, 10),
                                "median": np.median(x),
                                "p90": np.percentile(x, 90),
                                "tiny": sum(abs(x) < 1e-6),
                                "negative": sum(x < 0),
                            }
                        )
                if j:
                    layers.append(z)
                else:
                    summary.append(z)
        if row["split"] == native:
            heat.append(
                [
                    [
                        r["active"]
                        for r in layers
                        if r["label"] == label
                        and r["split"] == native
                        and r["stage"] == j
                    ]
                    for j in (1, 2, 3)
                ]
            )
write("layers", layers)
write("stage", summary)
write("distribution", distributions)
assert len(layers) == 648
plt.rcParams.update(
    {"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False}
)
fig, axes = plt.subplots(3, 1, figsize=(12, 6), layout="constrained")
for i, ax in enumerate(axes):
    width = 16 * 2**i
    data = np.array(heat)[:, i, :]
    ax.imshow(data / width, aspect="auto", vmin=0, vmax=1, cmap="GnBu")
    for (y, x), n in np.ndenumerate(data):
        ax.text(
            x,
            y,
            str(n),
            ha="center",
            va="center",
            color="white" if n / width > 0.7 else "#143453",
        )
    ax.set(
        yticks=range(3),
        yticklabels=["本地原模型", "RepDistiller", "imgclsmob"],
        xticks=range(18),
        xticklabels=[f"B{j:02d}" for j in range(1, 19)],
        title=f"阶段 {i + 1}　每块 {width} 条中间通道",
    )
fig.suptitle(
    "CIFAR-100 测试集活跃通道数  ·  各模型使用配套归一化，颜色深度表示活跃比例",
    fontsize=14,
)
fig.savefig("activation.png", dpi=150)
