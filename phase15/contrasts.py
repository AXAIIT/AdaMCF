"""Paired state-level contrasts. Loss units in CSV are unscaled."""

import math
from statistics import stdev

import numpy as np
from analyze import groups, results, save

metrics = []
for label in sorted({g for r in results for g in groups(r)}):
    rows = [r for r in results if label in groups(r)]
    for method in ["C", "D", "G2", "G3", "G5", "G11", "G21"]:
        chosen = [r for r in rows if r["method"] == method]
        for base in ["E", "C", "D", "G2", "G21", "random"]:
            if base == method:
                continue
            ref = [
                r for r in rows if r["method"] == ("E" if base == "random" else base)
            ]
            seeds = sorted({r["seed"] for r in chosen})
            x = []
            for a, b in zip(chosen, ref, strict=True):
                assert all(a[k] == b[k] for k in ("tag", "seed", "period"))
                x.append(a["gap"] - b["random_gap" if base == "random" else "gap"])
            z = np.array(x)
            per_seed = [
                np.mean([v for v, r in zip(x, chosen) if r["seed"] == s]) for s in seeds
            ]
            margin = (
                2.776445 * stdev(per_seed) / math.sqrt(5)
                if len(per_seed) == 5
                else None
            )
            metrics.append(
                {
                    "group": label,
                    "method": method,
                    "base": base,
                    "n": len(z),
                    "mean": z.mean(),
                    "median": np.median(z),
                    "win": sum(z < -1e-12),
                    "lose": sum(z > 1e-12),
                    "seeds": len(seeds),
                    "better_seeds": sum(v < -1e-12 for v in per_seed),
                    "lower": z.mean() - margin if margin else None,
                    "upper": z.mean() + margin if margin else None,
                    "early": np.mean(
                        [v for v, r in zip(x, chosen) if r["period"] < 50]
                    ),
                    "late": np.mean([v for v, r in zip(x, chosen) if r["period"] > 50]),
                    "no_first": np.mean(
                        [v for v, r in zip(x, chosen) if r["period"] > 1]
                    ),
                    "seed_gaps": str([round(float(v), 9) for v in per_seed]),
                }
            )
save("contrasts", metrics)
# Select a single static local weight using only the other seeds, never the test seed.
from analyze import avg, plans

lookup = {}


def key(r):
    return tuple(r[k] for k in ("depth", "seed", "tag", "period"))


import json

for t in plans:
    w = json.loads(t["weight"])
    if w[0] == 0:
        lookup.setdefault(key(t), {})[round(w[1] * 10)] = t
rows = []
for label in ["56_all", "56_G21", "56_C_all", "56_S_all", "56_transfer", "110_all"]:
    block = [r for r in results if r["method"] == "G5" and label in groups(r)]
    for seed in sorted({r["seed"] for r in block}):
        test = [r for r in block if r["seed"] == seed]
        train = (
            [r for r in block if r["seed"] != seed]
            if label != "110_all"
            else [r for r in results if r["method"] == "G5" and "56_all" in groups(r)]
        )

        def static(data, j):
            return np.mean(
                [lookup[key(r)][j]["val"] - lookup[key(r)][5]["val"] for r in data]
            )

        j = min(range(3, 8), key=lambda i: static(train, i))
        rows.append(
            dict(
                group=label,
                seed=seed,
                chosen=j / 10,
                vs_static=avg(test, "gap") - static(test, j),
                g5=avg(test, "gap"),
                **{f"alpha{i}": static(test, i) for i in range(3, 8)},
            )
        )
save("local_static", rows)
