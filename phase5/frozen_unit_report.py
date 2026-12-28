"""Independent validation of per-group importance and ordinary-only rescaling."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from frozen_policies import keys, models, seeds


def read(n):
    with open(n + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(n, t):
    with open(n + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=t[0])
        w.writeheader()
        w.writerows(t)


def ranks(x):
    _, i, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - 0.5 * c)[i.ravel()]


def rho(x, y):
    if np.ptp(x) == 0 or np.ptp(y) < 1e-6:
        return np.nan
    return np.corrcoef(ranks(x), ranks(y))[0, 1]


def pair_score(x, y):
    i, j = np.triu_indices(len(x), 1)
    m = abs(y[i] - y[j]) > 1e-6
    return (
        np.mean((np.sign((x[i[m]] - x[j[m]]) * (y[i[m]] - y[j[m]])) + 1) / 2)
        if m.any()
        else np.nan
    )


def norm(v):
    return v / (np.sqrt(np.square(v).sum() + 1e-8) + 1e-8)


def scores(z):
    raw = z["raw"]
    sizes = z["n"]
    d = dict(zip(keys, raw))
    d["equal"] = np.mean([norm(x) for x in raw], axis=0)
    for k in keys[3:]:
        for beta in [0.25, 0.5, 1.0]:
            d[k + str(beta)] = d[k] / sizes**beta
    return d


single = [r for i in range(4) for r in read(f"single_{i}")]
measures = []
dist = []
control = []
assert len(single) == 1308
for label, file in zip(models, ["current", "mit", "img"]):
    cells = {
        (int(r["stage"]), int(r["block"]), int(r["channel"])): int(r["inactive"])
        for r in read("../public110/" + file + "_channels")
        if r["split"] == "train_native"
    }
    live = np.zeros(2128, bool)
    for g in json.loads(Path("layout.json").read_text())["layers"]:
        if len(g["names"]) != 3:
            continue
        n = g["names"][0].split(".")
        for j in range(g["size"]):
            live[g["start"] + j] = not cells[int(n[0][-1]), int(n[1]) + 1, j]
    u = [r for r in single if r["model"] == label]
    ids = np.array([int(r["id"]) for r in u])
    assert len(set(ids)) == 436
    y = np.array([float(r["loss"]) for r in u])
    stage = np.array([int(r["stage"]) for r in u])
    shared = np.array([bool(int(r["shared"])) for r in u])
    block = np.array([int(r["layer"]) for r in u])
    for sh, j in itertools.product([0, 1], [1, 2, 3]):
        v = y[(shared == sh) & (stage == j)]
        dist.append(
            {
                "model": label,
                "shared": sh,
                "stage": j,
                "n": len(v),
                "mean": v.mean(),
                "med": np.median(v),
                "low": np.percentile(v, 10),
                "high": np.percentile(v, 90),
                "near": sum(abs(v) < 1e-6),
            }
        )
    for s in seeds:
        z = np.load(f"{label}_{s}.npz")
        for k, x in scores(z).items():
            a = x[ids]
            for name, mask in [
                ("ordinary", ~shared),
                ("live", live[ids]),
                ("live23", live[ids] & (stage >= 2)),
                ("shared", shared),
            ]:
                within = []
                win = []
                for layer in np.unique(block[mask]):
                    m = mask & (block == layer)
                    if sum(m) >= 3:
                        within.append(rho(a[m], y[m]))
                        win.append(pair_score(a[m], y[m]))
                measures.append(
                    {
                        "model": label,
                        "seed": s,
                        "scope": name,
                        "criterion": k,
                        "n": sum(mask),
                        "rho": rho(a[mask], y[mask]),
                        "within": np.nanmean(within),
                        "win": np.nanmean(win),
                        "valid_layers": sum(np.isfinite(win)),
                    }
                )
        rows = [
            json.loads(line)
            for line in Path(f"size_{label}_{s}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 50
        for q, g in itertools.groupby(rows, key=lambda r: r["q"]):
            t = list(g)
            for r in t[1:]:
                control.append(
                    {
                        "model": label,
                        "seed": s,
                        "q": q,
                        "rule": r["rule"],
                        "swap": r["swaps"],
                        "val_gain": t[0]["val"] - r["val"],
                        "diag_gain": t[0]["diag"] - r["diag"],
                    }
                )
save("single_effect", dist)
save("single_rank", measures)
save("ordinary_size", control)
