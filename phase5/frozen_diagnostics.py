"""Analyze candidate quality independent of test labels. Quantify static controls and shared-group effects."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from frozen_policies import keys, load, models, policies, pools, score, seeds


def save(n, t):
    with open(n + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=t[0].keys())
        w.writeheader()
        w.writerows(t)


def avg(v):
    return float(np.mean(list(v)))


def rank(v):
    _, ix, n = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - 0.5 * n)[ix.ravel()]


def rank_corr(x, y):
    if np.ptp(x) < 1e-6 or np.ptp(y) < 1e-6:
        return None
    return np.corrcoef(rank(x), rank(y))[0, 1]


def jacc(x, y):
    return len(set(x) & set(y)) / len(set(x) | set(y))


layers = json.loads(Path("layout.json").read_text())["layers"]
st = np.repeat(
    [0 if len(g["names"]) > 3 else g["size"] for g in layers],
    [g["size"] for g in layers],
)
size = np.array([g["size"] for g in layers])
start = np.array([g["start"] for g in layers])


def mac(plan):
    used = np.zeros(2128, int)
    used[plan] = 1
    w = {
        g["names"][0]: g["size"] - used[g["start"] : g["start"] + g["size"]].sum()
        for g in layers
    }
    d = [w["bn1.weight"], w["layer2.0.bn2.weight"], w["layer3.0.bn2.weight"]]
    c = d[0]
    v = 27 * c * 1024
    for j, target in enumerate(d):
        area = 1024 // (4**j)
        if j:
            v += c * target * area
        for i in range(18):
            v += 9 * w[f"layer{j + 1}.{i}.bn1.weight"] * (c + target) * area
            c = target
    return int(v + 100 * c)


assert mac([]) == 253155584
details = []
stable = []
bias = []
transfer = []
pair = []
for label in models:
    data = load(label)
    for q, t in data.items():
        for name in [
            *keys,
            "equal",
            "expanded",
            "expanded_fixed",
            "local",
            "calibrated",
        ]:
            picks = [t[s][policies(t, s)[name]]["plan"] for s in seeds]
            stable.append(
                {
                    "model": label,
                    "q": q,
                    "name": name,
                    "jacc": avg(
                        jacc(a, b) for a, b in itertools.combinations(picks, 2)
                    ),
                    "distinct": len(set(map(tuple, picks))),
                }
            )
        for s, v in t.items():
            p = pools(v)
            choices = policies(t, s)
            eq = v["equal"]
            base = {"model": label, "q": q, "seed": s}
            for rule, r in v.items():
                if rule.startswith(("F0", "G0", "FG", "F1", "G1")):
                    bias.append(
                        dict(
                            **base,
                            rule=rule,
                            swaps=q - len(set(eq["plan"]) & set(r["plan"])),
                            shared=sum(st[r["plan"]] == 0),
                            s2=sum(st[r["plan"]] == 32),
                            s3=sum(st[r["plan"]] == 64),
                            gain=score(eq, "val") - score(r, "val"),
                            diag=score(eq, "diag") - score(r, "diag"),
                            mac=mac(r["plan"]) - mac(eq["plan"]),
                        )
                    )
            for pool in ["local", "expanded", "calibrated"]:
                u = list({tuple(v[k]["plan"]): v[k] for k in p[pool]}.values())
                best = v[choices[pool]]
                refmac = mac(eq["plan"])
                for control in ["all", "same_shared", "matched"]:
                    subset = [
                        r
                        for r in u
                        if control == "all"
                        or {i for i in r["plan"] if not st[i]}
                        == {i for i in eq["plan"] if not st[i]}
                    ]
                    if control == "matched":
                        subset = [
                            r
                            for r in subset
                            if abs(mac(r["plan"]) - refmac) <= 0.005 * 253155584
                        ]
                    if not subset:
                        continue
                    chosen = min(subset, key=lambda r: score(r))
                    x = [score(r) for r in subset]
                    y = [score(r, "val") for r in subset]
                    details.append(
                        dict(
                            **base,
                            pool=pool,
                            control=control,
                            n=len(subset),
                            rho=rank_corr(x, y),
                            val_gain=score(eq, "val") - score(chosen, "val"),
                            diag_gain=score(eq, "diag") - score(chosen, "diag"),
                            swap=q - len(set(eq["plan"]) & set(chosen["plan"])),
                            mac=mac(chosen["plan"]) - refmac,
                            oracle=score(eq, "val") - min(y),
                        )
                    )
                if pool == "local":
                    continue
                fixed = v[choices[pool + "_fixed"]]
                other = [o for o in seeds if o != s]
                # Compare cross-fit weights chosen for each budget to one fixed across all budgets.
                once = min(
                    p[pool],
                    key=lambda k: avg(
                        score(table[o][k]) for table in data.values() for o in other
                    ),
                )
                fixed_all = v[once]
                joint = min(
                    p[pool], key=lambda k: avg(score(t[o][k], "val") for o in seeds)
                )
                transfer.append(
                    dict(
                        **base,
                        pool=pool,
                        rule=choices[pool],
                        fixed=choices[pool + "_fixed"],
                        all_fixed=once,
                        best_static_val=joint,
                        alpha=best["alpha"],
                        val=score(best, "val"),
                        fixed_val=score(fixed, "val"),
                        all_fixed_val=score(fixed_all, "val"),
                        hindsight_static=score(v[joint], "val"),
                        diag=score(best, "diag"),
                        fixed_diag=score(fixed, "diag"),
                        mac=mac(best["plan"]),
                    )
                )
            for i, j in itertools.combinations(keys, 2):
                pair.append(
                    dict(**base, k1=i, k2=j, jacc=jacc(v[i]["plan"], v[j]["plan"]))
                )
for k, t in [
    ("controlled", details),
    ("stable", stable),
    ("correction", bias),
    ("transfer", transfer),
    ("overlap", pair),
]:
    save(k, t)
