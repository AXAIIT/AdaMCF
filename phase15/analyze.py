"""Summarize archived frozen replay. One state is one statistical unit before seed averaging."""

import csv
import json
from pathlib import Path

import numpy as np


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def avg(rows, key):
    return float(np.mean([r[key] for r in rows]))


sets = {
    "C": [6],
    "D": [4],
    "E": [5],
    "G2": [6, 4],
    "G3": [4, 5, 6],
    "G5": list(range(3, 8)),
    "G11": list(range(11)),
    "G21": None,
}
results = []
plans = []
decisions = []
checks = []
keys = set()
for p in sorted(Path("raw").glob("*_*_*.json")):
    row = json.loads(p.read_bytes())
    dep, seed, tag, per = [row[k] for k in ("depth", "seed", "tag", "period")]
    meta = {k: row[k] for k in ("depth", "seed", "tag", "period", "quota")}
    keys.add((dep, seed, tag, per))
    assert row["error"] <= 1e-5
    checks.append(
        dict(
            **meta,
            error=row["error"],
            checks=row["checks"],
            seconds=row["seconds"],
            unique=len(row["plans"]) - 1,
        )
    )
    ix = np.array(row["mapping"])
    w = row["weights"]
    assert len(w) == len(ix) == 26 and len(set(map(tuple, w))) == 26

    def index(t, w=w):
        return w.index([0, t / 10, (10 - t) / 10])

    def ids(a, ix=ix, index=index):
        return ix[list(range(21)) if a is None else [index(t) for t in a]]

    e = ix[index(5)]
    c = ix[index(6)]
    d = ix[index(4)]
    loss = np.array(row["losses"]).reshape(-1, 20, 4).mean(2)
    acc = np.array(row["correct"]) / 5
    assert loss.shape == acc.shape and np.isfinite(loss).all()
    search = loss[:, :10]
    diag = loss[:, 10:15].mean(1)
    val = loss[:, 15:].mean(1)
    top = acc[:, 15:].mean(1)
    for j, k in enumerate(ix):
        plans.append(
            dict(
                **meta,
                weight=str(w[j]),
                ids=str(row["plans"][k]),
                structure=k,
                diag=diag[k],
                val=val[k],
                val_top=top[k],
                **{f"search{a}": b for a, b in enumerate(search[k])},
            )
        )
    for method, a in sets.items():
        pool = ids(a)
        picked = pool[search[pool].argmin(0)]
        if method == "G2":
            assert np.array_equal(picked, np.where(search[c] <= search[d], c, d))
        allpick = pool[search[pool].mean(1).argmin()]
        orig = pool[search[pool, 0].argmin()]
        for b, j in enumerate(picked):
            decisions.append(
                dict(
                    **meta,
                    method=method,
                    batch=b,
                    structure=j,
                    ids=str(row["plans"][j]),
                    search=search[j, b],
                    val=val[j],
                    diag=diag[j],
                    gap=val[j] - val[e],
                )
            )
        results.append(
            dict(
                **meta,
                method=method,
                unique=len(set(pool)),
                different=np.mean(picked != e),
                swap=np.mean(
                    [len(set(row["plans"][k]) - set(row["plans"][e])) for k in picked]
                ),
                distinct=len(set(picked)),
                search=search[picked, np.arange(10)].mean() - search[e].mean(),
                val_damage=val[picked].mean() - val[0],
                diag_damage=diag[picked].mean() - diag[0],
                top_drop=top[0] - top[picked].mean(),
                gap=np.mean(val[picked] - val[e]),
                diag_gap=np.mean(diag[picked] - diag[e]),
                acc_gap=np.mean(top[picked] - top[e]),
                orig_gap=loss[orig, 10] - loss[e, 10],
                orig_val=val[orig] - val[e],
                all_gap=val[allpick] - val[e],
                oracle_gap=val[pool].min() - val[e],
                regret=val[picked].mean() - val[pool].min(),
                better=np.mean(val[picked] < val[e]),
                worse=np.mean(val[picked] > val[e]),
                g2_C=np.mean(picked == c),
                g2_D=np.mean(picked == d),
                cd_diff=int(c != d),
                random_gap=(val[c] + val[d]) / 2 - val[e],
                cd_best=min(val[c], val[d]) - val[e],
                choose_best=np.mean(val[picked] == min(val[c], val[d])),
                outside=int(e not in [c, d]),
            )
        )
assert len(keys) == len(checks) == 300
save("states", results)
save("candidates", plans)
save("decisions", decisions)
save("audit", checks)


def groups(r):
    tag = r["tag"]
    dep = r["depth"]
    if dep == 110:
        labels = ["110_all", "110_" + tag]
    elif tag in ("S", "C"):
        labels = ["56_old_" + tag]
    else:
        labels = (
            ["56_all", "56_" + tag, "56_" + tag[0] + "_all"]
            if tag != "G21"
            else ["56_all", "56_G21"]
        )
        if tag != "G21":
            labels += ["56_transfer"]
        if r["seed"] != 42:
            labels += ["56_new"]
    return labels


def describe(label, rows):
    return dict(
        group=label,
        n=len(rows),
        **{k: avg(rows, k) for k in list(results[0])[6:]},
        win=sum(r["gap"] < -1e-12 for r in rows),
        lose=sum(r["gap"] > 1e-12 for r in rows),
    )


summary = []
pairs = []
for label in sorted({g for r in results for g in groups(r)}):
    allrows = [r for r in results if label in groups(r)]
    for method in sets:
        rr = [r for r in allrows if r["method"] == method]
        summary.append(dict(method=method, **describe(label, rr)))
    for seed in sorted({r["seed"] for r in allrows}):
        for subset in ["all", "late", "early", "no_first"]:
            block = [
                r
                for r in allrows
                if r["seed"] == seed
                and (
                    subset == "all"
                    or subset == "late"
                    and r["period"] > 50
                    or subset == "early"
                    and r["period"] <= 50
                    or subset == "no_first"
                    and r["period"] > 1
                )
            ]
            if not block:
                continue
            out = {"seed": seed, "group": label, "subset": subset, "n": len(block) // 8}
            g2 = [r for r in block if r["method"] == "G2"]
            for method in sets:
                base = [r for r in block if r["method"] == method]
                out[method] = avg(g2, "gap") - avg(base, "gap")
            for k in [
                "diag_gap",
                "acc_gap",
                "orig_gap",
                "orig_val",
                "all_gap",
                "random_gap",
                "cd_best",
                "cd_diff",
                "outside",
                "different",
            ]:
                out[k] = avg(g2, k)
            pairs.append(out)
save("summary", summary)
save("pairs", pairs)
print(
    "states, maximum numerical error, checks",
    len(checks),
    max(t["error"] for t in checks),
    sum(r["checks"] for r in checks),
)
