"""Offline analysis only. Run in output/g21_reliability, adjacent to repeat56_results."""

import csv
import json
from pathlib import Path

import numpy as np


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rank(a):
    t = a[:, None] - a[None, :]
    return 1 + (t > 0).sum(1) + 0.5 * ((t == 0).sum(1) - 1)


def corr(a, b):
    x = a - a.mean()
    y = b - b.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return x @ y / den if den else np.nan


def metrics(x, y):
    i, j = np.triu_indices(len(x), 1)
    a = np.sign(x[i] - x[j])
    b = np.sign(y[i] - y[j])
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return corr(rank(x), rank(y)), a @ b / den if den else np.nan, corr(x, y)


seeds = [0, 1, 2, 42, 123]
states = []
raw = []

xs = []
ys = []
membership = []
roots = {}
for seed in seeds:
    d = Path(
        "../phase11_seed42/full/56/G21"
        if seed == 42
        else f"../repeat56_results/full/{seed}_G21"
    )
    roots[seed] = d
    m = json.loads((d / "meta.json").read_bytes())
    assert m["seed"] == seed
    weights = m["weights"]
    assert len(weights) == 21 and weights[3] == [0, 0.6, 0.4]
    ids = np.load(d / "ids.npz")
    assert len(np.unique(np.concatenate([ids[k].ravel() for k in ids.files]))) == 50000
    assert not np.intersect1d(ids["search"], ids["diagnostic"]).size
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    assert len(ps) == 100
    for i, p in enumerate(ps):
        assert (
            p["verified"]
            and p["period"] == i + 1
            and p["search_index"] == i % 10
            and p["diagnostic_index"] == i % 5
        )
        plans = [p["sets"][j] for j in p["map"]]
        assert len(plans) == 21 and plans[3] == p["sets"][p["references"]["C"]]
        X, Y = [
            np.array([t[k] for t in plans], dtype=float) for k in ["search", "held"]
        ]
        assert X.shape == Y.shape == (21, 4) and np.isfinite(X + Y).all()
        xs.append(X)
        ys.append(Y)
        membership.append(p["map"])
        x = X.mean(1)
        y = Y.mean(1)
        w = x.argmin()
        assert w == p["winner"] and plans[w]["ids"] == p["chosen"]
        u = np.sort(np.unique(p["map"], return_index=True)[1])
        assert len(u) == p["unique"]
        a, b = x[u], y[u]
        r, t, h = metrics(a, b)
        rw, tw, hw = metrics(x, y)
        first = np.min(b)
        base = np.mean(p["base"])
        ix = rank(b)
        diff = X[3] - X[w]
        g = set(plans[w]["ids"])
        c = set(plans[3]["ids"])

        def cnt(s):
            return [
                sum(l <= v < r for v in s)
                for l, r in [(0, 144), (144, 432), (432, 1008), (1008, 1072)]
            ]

        delta = np.subtract(cnt(g), cnt(c))
        loo = [np.delete(X, j, axis=1).mean(1).argmin() for j in range(4)]
        states.append(
            {
                "seed": seed,
                "period": i + 1,
                "phase": i // 20 + 1,
                "unique": len(u),
                "rho": r,
                "tau": t,
                "pearson": h,
                "rho21": rw,
                "tau21": tw,
                "winner": w,
                "weights": str(weights[w]),
                "c_rank": ix[np.where(np.asarray(p["map"])[u] == p["map"][3])[0][0]],
                "rank": ix[np.where(np.asarray(p["map"])[u] == p["map"][w])[0][0]],
                "top1": int(y[w] == first),
                "top3": int(sum(b < y[w]) < 3),
                "c_top": int(y[3] == first),
                "base": base,
                "search_gain": x[3] - x[w],
                "gap": y[w] - y[3],
                "regret": y[w] - first,
                "c_regret": y[3] - first,
                "regret_random": b.mean() - first,
                "ordinary_rank": (b < y[w]).sum() + 1,
                "c_damage": y[3] - base,
                "g_damage": y[w] - base,
                "true_gain": y[3] - first,
                "consistency": sum(diff > 0),
                "se": diff.std(ddof=1) / 2,
                "loo_keep": sum(p["map"][j] == p["map"][w] for j in loo),
                "swaps": len(g - c),
                "g_only": str(sorted(g - c)),
                "c_only": str(sorted(c - g)),
                "d1": delta[0],
                "d2": delta[1],
                "d3": delta[2],
                "shared": delta[3],
                "g_shared": cnt(g)[-1],
                "c_shared": cnt(c)[-1],
                "search_index": i % 10,
                "diag_index": i % 5,
            }
        )
        for j, q in enumerate(plans):
            raw.append(
                dict(
                    seed=seed,
                    period=i + 1,
                    index=j,
                    weights=str(weights[j]),
                    structure=p["map"][j],
                    ids=str(q["ids"]),
                    search=x[j],
                    held=y[j],
                    selected=int(j == w),
                    regret=y[j] - first,
                    **{
                        k + str(z): arr[j, z]
                        for k, arr in [("search", X), ("held", Y)]
                        for z in range(4)
                    },
                )
            )
save("states", states)
save("raw", raw)
X, Y = np.array(xs), np.array(ys)
s = np.repeat(seeds, 100)
x = X.mean(2)
y = Y.mean(2)
I = np.arange(len(s))
W = x.argmin(1)
C = np.full(len(s), 3)
mem = np.array(membership)
D = X[:, 3:4] - X
gain = D.mean(2)
err = D.std(2, ddof=1) / 2
votes = (D > 0).sum(2)
loo = np.stack([np.delete(X, j, axis=2).mean(2).argmin(1) for j in range(4)], axis=1)
agree = (mem[I[:, None], loo] == mem[I, W, None]).sum(1)
pool = {}


def add(name, param, idx):
    pool.setdefault(name, {})[str(param)] = idx


def gate(flag):
    return np.where(flag, W, C)


def choose(score):
    j = score.argmax(1)
    return np.where(score[I, j] > 0, j, C)


add("C", "fixed", C)
add("G21", "raw", W)
for v in [0, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064]:
    add("threshold", v, gate(gain[I, W] > v))
for v in [1, 2, 3, 4]:
    add("votes", v, gate(votes[I, W] >= v))
    add("jackknife", v, gate(agree >= v))
    add("vote_search", v, choose(np.where(votes >= v, gain, 0)))
for l in [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4]:
    bound = gain - l * err
    add("paired_gate", l, gate(bound[I, W] > 0))
    add("paired_search", l, choose(bound))
    add("unpaired", l, (x + l * X.std(2, ddof=1) / 2).argmin(1))
for j in range(21):
    add("fixed_grid", j, np.full(len(s), j))
for v in [3, 4]:
    for l in [0.5, 1, 1.5, 2]:
        add("combined", f"{v}/{l}", choose(np.where(votes >= v, gain - l * err, 0)))
pool["joint"] = {
    name + "=" + k: idx
    for name, options in list(pool.items())
    if name != "fixed_grid"
    for k, idx in options.items()
}
folds = []
choices = []
summary = []
tuning = []


def evaluate(mask, j):
    h = y[I, j]
    diff = h - y[:, 3]
    reg = h - y.min(1)
    changed = mem[I, j] != mem[:, 3]

    def avg(v):
        return v[mask].mean()

    def count(v):
        return int(v[mask].sum())

    return {
        "gap": avg(diff),
        "vs_G": avg(h - y[I, W]),
        "regret": avg(reg),
        "better": count(diff < 0),
        "worse": count(diff > 0),
        "changed": count(changed),
        "hits": count(reg == 0),
        "harm": count(diff > 0.005),
        "p95": np.quantile(reg[mask], 0.95),
        "gross_loss": avg(np.maximum(diff, 0)),
        "gross_gain": avg(np.maximum(-diff, 0)),
    }


for name, options in pool.items():
    idx = np.zeros(500, dtype=int)
    for seed in seeds:
        train = s != seed
        test = ~train
        scores = {
            k: float((y[I, j] - y[:, 3])[train].mean()) for k, j in options.items()
        }
        k = min(scores, key=scores.get)
        for key, v in scores.items():
            tuning.append(
                {
                    "method": name,
                    "excluded": seed,
                    "parameter": key,
                    "train_gap": v,
                    "selected": int(key == k),
                }
            )
        idx[test] = options[k][test]
        folds.append(
            dict(
                method=name,
                seed=seed,
                param=k,
                train_gap=scores[k],
                **evaluate(test, idx),
            )
        )
    for i, j in enumerate(idx):
        choices.append(
            {
                "method": name,
                "seed": s[i],
                "period": i % 100 + 1,
                "candidate": j,
                "search": x[i, j],
                "held": y[i, j],
                "gap": y[i, j] - y[i, 3],
                "regret": y[i, j] - y[i].min(),
            }
        )
    f = [v for v in folds if v["method"] == name]
    summary.append(
        dict(
            method=name,
            beats_C=sum(r["gap"] < 0 for r in f),
            beats_G=sum(r["vs_G"] < 0 for r in f),
            worst=max(v["gap"] for v in f),
            **evaluate(s >= 0, idx),
        )
    )
save("folds", folds)
save("choices", choices)
save("summary", summary)
save("tuning", tuning)


# Fine-grid sensitivity: do not use this retrospective sweep to replace the primary folds.
def group(label, mask):
    rows = [states[i] for i in I[mask]]

    def avg(k):
        a = np.array([r[k] for r in rows])
        return np.nanmean(a) if np.isfinite(a).any() else np.nan

    gap = (y[I, W] - y[:, 3])[mask]
    return dict(
        label=label,
        n=len(rows),
        valid=sum(np.isfinite(r["rho"]) for r in rows),
        **{
            k: avg(k)
            for k in [
                "rho",
                "tau",
                "pearson",
                "rho21",
                "tau21",
                "rank",
                "c_rank",
                "top1",
                "top3",
                "c_top",
                "search_gain",
                "gap",
                "regret",
                "c_regret",
                "regret_random",
            ]
        },
        better=sum(gap < 0),
        worse=sum(gap > 0),
        gross_loss=gap[gap > 0].sum(),
        gross_gain=-gap[gap < 0].sum(),
        total=gap.sum(),
    )


gainw = gain[I, W]
gaps = y[I, W] - y[:, 3]
valid = np.isfinite([r["rho"] for r in states])
report = [group("all", s >= 0), group("rankable", valid)]
for label, arr in [("seed", s)] + [
    (k, np.array([r[k] for r in states]))
    for k in [
        "phase",
        "consistency",
        "loo_keep",
        "swaps",
        "g_shared",
        "winner",
        "diag_index",
    ]
]:
    for v in np.unique(arr):
        report.append(group(f"{label}_{v}", arr == v))
for k, mask in {
    "strict": gainw > 0,
    "no_shared": np.array([r["g_shared"] == 0 for r in states]),
    "vote4": votes[I, W] == 4,
    "no_GW": np.array(weights)[W, 2] == 0,
    "has_GW": np.array(weights)[W, 2] > 0,
    "L1": np.array(weights)[W, 0] > 0,
    "zero_L1": np.array(weights)[W, 0] == 0,
    "more_stage3": np.array([r["d3"] > 0 for r in states]),
    "not_more_stage3": np.array([r["d3"] <= 0 for r in states]),
}.items():
    report.append(group(k, mask))
for lo, hi in zip(
    [0, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032],
    [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 1],
):
    report.append(group(f"gain_{lo}_{hi}", (gainw > lo) & (gainw <= hi)))
save("groups", report)
save("accepted", [t for t in states if t["search_gain"] > 0.032])
sensitivity = []
for v in np.arange(0, 81) * 0.001:
    j = gate(gainw > v)
    sensitivity.append(
        dict(
            threshold=v,
            **evaluate(s >= 0, j),
            **{f"s{seed}": evaluate(s == seed, j)["gap"] for seed in seeds},
        )
    )
save("sensitivity", sensitivity)
robust = []
for family, grid in [
    ("fine", np.arange(81) * 0.001),
    ("half", np.arange(161) * 0.0005),
    ("shifted", [0, 0.00075, 0.0015, 0.003, 0.006, 0.012, 0.024, 0.048, 0.096]),
    (
        "coarse",
        [0, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064],
    ),
]:
    for seed in seeds:
        train = s != seed
        opt = min(grid, key=lambda v: np.where(gainw > v, gaps, 0)[train].mean())
        robust.append(
            dict(
                grid=family,
                seed=seed,
                threshold=opt,
                **evaluate(s == seed, gate(gainw > opt)),
            )
        )
save("robust", robust)
# Evaluate random subsets including C exactly, resolving ties by original grid order.
from math import comb

order = np.argsort(x, axis=1, kind="stable")
subset = []
for size in [1, 2, 3, 4, 6, 8, 10, 15, 21]:
    pr = np.zeros_like(x)
    den = comb(20, size - 1)
    for row in I:
        for pos, j in enumerate(order[row]):
            if j == 3:
                pr[row, j] = comb(20 - pos, size - 1) / den
                break
            if size > 1:
                pr[row, j] = comb(19 - pos, size - 2) / den
    assert np.allclose(pr.sum(1), 1)
    subset.append(
        {
            "size": size,
            "gain": (pr * (x[:, 3:4] - x)).sum(1).mean(),
            "gap": (pr * (y - y[:, 3:4])).sum(1).mean(),
            "regret": (pr * (y - y.min(1, keepdims=True))).sum(1).mean(),
        }
    )
save("size", subset)
edge = []
for j, w in enumerate(weights):
    edge.append(
        dict(
            index=j,
            weights=str(w),
            wins=sum(W == j),
            search_gap=(x[:, j] - x[:, 3]).mean(),
            **evaluate(s >= 0, np.full(len(s), j)),
        )
    )
save("weights", edge)
top = []
for n in [3, 5, 8, 10, 15]:
    rhos = []
    taus = []
    for i in I:
        idx = np.sort(np.unique(mem[i], return_index=True)[1])
        if len(idx) < n:
            continue
        a = idx[np.argsort(x[i, idx], kind="stable")[:n]]
        if x[i, a[-1]] == x[i, a[0]] or y[i, a[-1]] == y[i, a[0]]:
            continue
        rho, tau, _ = metrics(x[i, a], y[i, a])
        rhos.append(rho)
        taus.append(tau)
    top.append({"n": n, "valid": len(rhos), "rho": np.mean(rhos), "tau": np.mean(taus)})
save("top", top)
print(
    "constant search,diagnostic",
    sum(np.ptp(x, axis=1) == 0),
    sum(np.ptp(y, axis=1) == 0),
)
# Conditional rankings, matched state checks and structural contrasts.
extra = []
for i in I:
    idx = np.sort(np.unique(mem[i], return_index=True)[1])
    a = idx[np.argsort(x[i, idx], kind="stable")]
    above = y[i, a[0]] - y[i, a[1]]
    rec = {
        "seed": s[i],
        "period": i % 100 + 1,
        "rankable": int(valid[i]),
        "top_gap": x[i, a[1]] - x[i, a[0]],
        "held_gap": above,
        "any_tie": int(len(set(x[i, idx])) < len(idx)),
        "unique_best": int(
            sum(y[i, idx] == y[i, W[i]]) == 1 and y[i, W[i]] == min(y[i, idx])
        ),
        "c_in3": int(sum(x[i, idx] < x[i, 3]) < 3),
        "diag_spread": np.ptp(y[i, a]),
        "search_spread": np.ptp(x[i, a]),
    }
    for j in (3, 5):
        z = a[:j]
        rec[f"top{j}_strict"] = int(len(set(x[i, z])) == len(set(y[i, z])) == j)
        rec[f"top{j}_rho"] = metrics(x[i, z], y[i, z])[0]
    extra.append(rec)
save("head", extra)
# Estimated upper bounds / effects without changing the states.
regimes = []
for name, keep in {
    "all": np.arange(21),
    "no_L1": np.where(np.array(weights)[:, 0] == 0)[0],
    "keep_GW": np.where(np.array(weights)[:, 2] > 0)[0],
    "C_neighbours": [2, 3, 4],
    "C_and_GW": [0, 3],
    "C_and_2": [2, 3],
}.items():
    j = np.asarray(keep)[x[:, keep].argmin(1)]
    for key, mask in [("all", s >= 0)] + [(a, s == a) for a in seeds]:
        regimes.append(
            dict(
                pool=name,
                seed=key,
                search_gain=gain[I, j][mask].mean(),
                **evaluate(mask, j),
            )
        )
save("pools", regimes)
# Additional exploratory tests anchored to a fixed weight learned on training seeds.
alt = []
for seed in seeds:
    tr = s != seed
    te = ~tr
    j = y[tr].mean(0).argmin()
    for grid, values in [
        ("coarse", list(map(float, pool["threshold"]))),
        ("fine", np.arange(81) * 0.001),
    ]:
        margin = x[:, j] - x[I, W]
        change = y[I, W] - y[:, j]
        cut = min(values, key=lambda v: np.where(margin > v, change, 0)[tr].mean())
        choice = np.where(margin > cut, W, j)
        alt.append(
            dict(
                grid=grid,
                seed=seed,
                anchor=j,
                threshold=cut,
                accepted=int((te & (margin > cut)).sum()),
                vs_anchor=(y[I, choice] - y[:, j])[te].mean(),
                **evaluate(te, choice),
            )
        )
save("anchor", alt)
# Per-seed descriptive effects of potential explanatory factors.
struct = []
for seed in seeds:
    for label, flag in {
        "late": I % 100 >= 60,
        "no_shared": np.array([r["g_shared"] == 0 for r in states]),
        "extra_stage3": np.array([r["d3"] > 0 for r in states]),
        "other": np.array([r["d3"] <= 0 for r in states]),
        "L1": np.array(weights)[W, 0] > 0,
    }.items():
        struct.append(dict(seed=seed, **group(label, (s == seed) & flag)))
save("struct", struct)
# Exploratory, after the primary analysis. Train a challenger on four seeds only.
pairs = []
for seed in seeds:
    train = s != seed
    test = ~train
    for mode in ["fixed_then_pair", "best_pair", "best_pair_gate"]:
        grid = (
            [0]
            if mode != "best_pair_gate"
            else [
                0,
                0.0001,
                0.00025,
                0.0005,
                0.001,
                0.002,
                0.004,
                0.008,
                0.016,
                0.032,
                0.064,
            ]
        )
        candidates = (
            [int(y[train].mean(0).argmin())]
            if mode == "fixed_then_pair"
            else [j for j in range(21) if j != 3]
        )
        scores = {}
        for j in candidates:
            for threshold in grid:
                ix = np.where(x[:, 3] - x[:, j] > threshold, j, 3)
                scores[j, threshold] = (y[I, ix] - y[:, 3])[train].mean()
        j, t = min(scores, key=scores.get)
        ix = np.where(x[:, 3] - x[:, j] > t, j, 3)
        pairs.append(
            dict(
                mode=mode,
                seed=seed,
                challenger=j,
                weights=str(weights[j]),
                threshold=t,
                train_gap=scores[j, t],
                vs_challenger=(y[I, ix] - y[:, j])[test].mean(),
                **evaluate(test, ix),
            )
        )
save("challenger", pairs)
