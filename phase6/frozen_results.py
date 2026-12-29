"""Run from the extracted phase7 results. No GPU or model required."""

import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def rank(x):
    _, i, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - (c - 1) / 2)[i]


def corr(x):
    return np.corrcoef(np.stack([rank(v) for v in x]))


p = json.loads(Path(__file__).with_name("pools.json").read_bytes())
names = p["pools"]["F"]
tags = ["Q5", "Q4", "Act", "noL1", "noRMS"]
labels = ["L1", "RMS", "Cos", "Fisher", "GW", "Act"]
pools = {
    "all": names,
    "mix53": names[:53],
    "C": ["random1"],
    "equal": ["equal"],
    "M5": ["random1", "random21", "random10", "random15", "random20"],
    "B12": [
        "equal",
        "random1",
        "Fisher",
        "GW",
        "random20",
        "random10",
        "random6",
        "random21",
        "random24",
        "random28",
        "random7",
        "random27",
    ],
    "sharedSingles": ["L1", "RMS", "Fisher", "GW"],
    "single": names[-5:],
}
cand = []
sel = []
pairs = []
co = []
crit = []
state = []
for d in sorted(Path(".").glob("1??_??")):
    r = json.loads((d / "data.json").read_bytes())
    s, t = r["seed"], r["period"]
    meta = {"seed": s, "period": t + 1}
    a = np.load(d / "scores.npz")
    active = np.ones(2128, bool)
    active[a["used"].astype(int)] = False
    z = np.vstack([a["raw"], a["act"]])
    sh = set()
    within = []
    for g in r["layers"]:
        start = g["start"]
        j = np.arange(start, start + g["size"])
        if len(g["names"]) > 3:
            sh.update(j)
        j = j[active[j]]
        if len(j) >= 4:
            within.append(corr(z[:, j]))
    rho = corr(z[:, active])
    intra = np.nanmean(within, axis=0)
    assert len(set(a["ids"])) == 1500
    res = r["results"]
    val = np.array([x["metrics"] for x in res])
    assert val.shape == (len(res), 2, 8) and np.isfinite(val).all()
    base = np.array(r["baseline"]).reshape(2, 2, 4).mean(2)
    scores = val.reshape(len(res), 2, 2, 4).mean(3)
    lookup = r["plans"]
    assert len(lookup) == 287
    state.append(
        dict(
            **meta,
            replay=r["replay"],
            distinct=len(res),
            base_search=base[0, 0],
            base_held=base[0, 1],
            base_top1=base[1, 1],
            checkpoint=r["checkpoint"],
            score_hash=r["score_file"],
        )
    )

    def ids(j, res=res):
        return set(res[j]["ids"])

    solo = [lookup["Q5/" + k] for k in names[-5:]] + [lookup["Act/Cos"]]
    for j, k in enumerate(labels):
        ci = solo[j]
        crit.append(
            dict(
                **meta,
                criterion=k,
                shared=len(ids(ci) & sh),
                search=scores[ci, 0, 0],
                held=scores[ci, 0, 1],
                damage=scores[ci, 0, 1] - base[0, 1],
                accuracy=scores[ci, 1, 1],
            )
        )
    for j, l in combinations(range(6), 2):
        co.append(
            dict(
                **meta,
                a=labels[j],
                b=labels[l],
                rho=rho[j, l],
                layer_rho=intra[j, l],
                overlap=len(ids(solo[j]) & ids(solo[l])) / r["quota"],
                same=int(solo[j] == solo[l]),
            )
        )
    plan = {}
    for tag in tags:
        by = {k: lookup[tag + "/" + k] for k in names if tag + "/" + k in lookup}
        for k, j in by.items():
            w = np.array(p["bank"][k], np.float32)
            if tag in ("Q4", "noL1", "noRMS"):
                w[{"Q4": 2, "noL1": 0, "noRMS": 1}[tag]] = 0
            w /= w.sum()
            cand.append(
                dict(
                    **meta,
                    tag=tag,
                    rule=k,
                    actual_rule="Act" if tag == "Act" and k == "Cos" else k,
                    **{
                        "w_" + (label): float(w[num])
                        for num, label in enumerate(labels[:5])
                        if label != "Cos"
                    },
                    w_Cos=0.0 if tag == "Act" else float(w[2]),
                    w_Act=float(w[2]) if tag == "Act" else 0.0,
                    **{f"acc_{i + 1}": float(v) for i, v in enumerate(val[j, 1])},
                    structure=j,
                    ids=" ".join(map(str, sorted(ids(j)))),
                    search=scores[j, 0, 0],
                    held=scores[j, 0, 1],
                    held_top1=scores[j, 1, 1],
                    **{f"ce_{i + 1}": v for i, v in enumerate(val[j, 0])},
                )
            )
        for pool, opts in pools.items():
            js = [k for k in names if k in by and k in opts]
            best = min(js, key=lambda k, by=by, scores=scores: scores[by[k], 0, 0])
            j = by[best]
            row = dict(
                **meta,
                tag=tag,
                pool=pool,
                winner=best,
                structure=j,
                n=len(js),
                unique=len({by[k] for k in js}),
                search=scores[j, 0, 0],
                held=scores[j, 0, 1],
                damage=scores[j, 0, 1] - base[0, 1],
                top1=scores[j, 1, 1],
                top1_drop=base[1, 1] - scores[j, 1, 1],
                oracle=min(scores[by[k], 0, 1] for k in js),
                shared=len(ids(j) & sh),
            )
            plan[tag, pool] = row
            sel.append(row)
    for pool in pools:
        for tag, ref in [
            ("Q4", "Q5"),
            ("Act", "Q5"),
            ("Act", "Q4"),
            ("noL1", "Q5"),
            ("noRMS", "Q5"),
        ]:
            u, v = plan[tag, pool], plan[ref, pool]
            pairs.append(
                dict(
                    **meta,
                    pool=pool,
                    contrast=tag + "-" + ref,
                    swaps=len(ids(u["structure"]) - ids(v["structure"])),
                    search=u["search"] - v["search"],
                    held=u["held"] - v["held"],
                    top1=u["top1"] - v["top1"],
                    oracle=u["oracle"] - v["oracle"],
                )
            )
assert len(state) == 50 and len(cand) == 14350
for k, x in [
    ("states", state),
    ("candidates", cand),
    ("selected", sel),
    ("paired", pairs),
    ("rank", co),
    ("single", crit),
]:
    save(k, x)


def avg(g, k):
    return mean(x[k] for x in g)


summ = []
for subset in [0, 101, 102, 103, 104, 105]:
    for pool in pools:
        for c in dict.fromkeys(x["contrast"] for x in pairs):
            g = [
                x
                for x in pairs
                if x["pool"] == pool
                and x["contrast"] == c
                and (not subset or x["seed"] == subset)
            ]
            summ.append(
                {
                    "seed": subset,
                    "pool": pool,
                    "contrast": c,
                    "n": len(g),
                    "changed": sum(bool(x["swaps"]) for x in g),
                    "swaps": avg(g, "swaps"),
                    "search": avg(g, "search"),
                    "held": avg(g, "held"),
                    "median": median(x["held"] for x in g),
                    "wins": sum(x["held"] < 0 for x in g),
                    "ties": sum(x["held"] == 0 for x in g),
                    "losses": sum(x["held"] > 0 for x in g),
                    "top1": avg(g, "top1"),
                    "oracle": avg(g, "oracle"),
                }
            )
save("summary", summ)
# Paired comparisons using one identical weight template at a time.
weights = []
for tag in tags[1:]:
    for k in names[:53]:
        u = [v for v in cand if v["tag"] == tag and v["rule"] == k]
        v = [v for v in cand if v["tag"] == "Q5" and v["rule"] == k]
        gaps = [l["held"] - b["held"] for l, b in zip(u, v)]
        assert len(gaps) == 50
        weights.append(
            {
                "tag": tag,
                "rule": k,
                "mean_held": mean(gaps),
                "median_held": median(gaps),
                "win": sum(g < 0 for g in gaps),
                "loss": sum(g > 0 for g in gaps),
                "mean_acc": avg(u, "held_top1") - avg(v, "held_top1"),
            }
        )
save("by_weight", weights)
# Compare each tag with its own pool of individual criteria, on both splits.
cross = []
for tag in tags:
    for k in ("all", "M5", "B12", "mix53", "C"):
        for s in range(101, 106):
            subset = [v for v in sel if v["tag"] == tag and v["seed"] == s]
            a = [v for v in subset if v["pool"] == k]
            b = [v for v in subset if v["pool"] == "single"]
            for u, v in zip(a, b):
                assert u["period"] == v["period"]
                singles = {
                    x["structure"]
                    for x in cand
                    if x["tag"] == tag
                    and x["seed"] == s
                    and x["period"] == u["period"]
                    and x["rule"] in names[-5:]
                }
                cross.append(
                    {
                        "tag": tag,
                        "pool": k,
                        "seed": s,
                        "period": u["period"],
                        "novel": int(u["structure"] not in singles),
                        "search": u["search"] - v["search"],
                        "held": u["held"] - v["held"],
                        "acc": u["top1"] - v["top1"],
                    }
                )
save("vs_single", cross)
for title, data, by, metrics in [
    ("correlations", co, ["a", "b"], ["rho", "layer_rho", "overlap", "same"]),
    (
        "criteria",
        crit,
        ["criterion"],
        ["shared", "search", "held", "damage", "accuracy"],
    ),
    (
        "performance",
        sel,
        ["pool", "tag"],
        [
            "n",
            "unique",
            "search",
            "held",
            "damage",
            "top1",
            "top1_drop",
            "oracle",
            "shared",
        ],
    ),
]:
    out = []
    for key in sorted({tuple(v[f] for f in by) for v in data}):
        g = [v for v in data if tuple(v[f] for f in by) == key]
        out.append(dict(zip(by, key)) | {f: avg(g, f) for f in metrics})
    save(title, out)
