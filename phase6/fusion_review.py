"""Offline only. Run from the p2_repeat_acf71bc archive. Requires NumPy."""

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

out = Path("fusion_review")
out.mkdir(exist_ok=True)


def save(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


p = json.loads(Path("protocol.json").read_bytes())["pools"]
names = p["pools"]["F"]
ix = names.index
alpha = np.array([p["bank"][k] for k in names], np.float32)
single = np.arange(53, 58)
fusion = np.arange(53)
assert names[-5:] == ["L1", "RMS", "Cos", "Fisher", "GW"] and np.array_equal(
    alpha[single], np.eye(5)
)
N = 500
I = np.arange(N)
seeds = 101 + I // 100
idx = np.empty((N, 58), int)
held = np.full((N, 58), np.nan)
loss = np.empty((N, 58, 4))
shared = np.zeros_like(idx)
gids = []
choices = []
for seed in range(101, 106):
    d = Path("full") / str(seed) / "F"
    log = list(map(json.loads, (d / "diagnostics/zo.jsonl").read_bytes().splitlines()))
    layers = log[0]["layers"]
    sh = {
        j
        for g in layers
        if len(g["names"]) > 3
        for j in range(g["start"], g["start"] + g["size"])
    }
    assert len(sh) == 112
    dec = [x for x in log if x["event"] == "decision"]
    assert len(dec) == 100
    for t, x in enumerate(dec):
        i = len(choices)
        assert x["period"] == t and list(x["choices"]) == names and x["unique"] > 1
        ids = [tuple(k["ids"]) for k in x["sets"]]
        known = {
            tuple(sorted(v["selected"])): np.mean(v["losses"])
            for v in x["held"].values()
        }
        idx[i] = list(x["choices"].values())
        for j, k in enumerate(idx[i]):
            loss[i, j] = x["sets"][k]["search"]
            held[i, j] = known.get(ids[k], np.nan)
            shared[i, j] = len(sh.intersection(ids[k]))
        gids.append(ids)
        choices.append(ix(x["rule"]))
assert len(choices) == N and np.isfinite(loss).all()
L = loss.mean(2)
assert np.array_equal(L.argmin(1), choices)
# Select on three microbatches, evaluate on the fourth. State and bank remain fixed.
train3 = (4 * L[:, :, None] - loss) / 3


def pick(pool):
    b = np.asarray(sorted(pool))
    return b[L[:, b].argmin(1)]


def cv(pool):
    b = np.asarray(sorted(pool))
    z = b[train3[:, b].argmin(1)]
    return loss[I[:, None], z, np.arange(4)].mean(1)


def unique(pool):
    return 1 + (np.diff(np.sort(idx[:, pool], axis=1), axis=1) != 0).sum(1)


def greedy(fit, allowed, n, base=()):
    selected = list(base)
    cur = L[:, selected].min(1) if selected else np.full(N, 1e5)
    while len(selected) < n:
        k = min(
            (k for k in allowed if k not in selected),
            key=lambda k: np.minimum(cur, L[:, k])[fit].mean(),
        )
        selected.append(k)
        cur = np.minimum(cur, L[:, k])
    return selected


pools = {
    "S5": single,
    "S4_noCos": single[[0, 1, 3, 4]],
    "S2": single[-2:],
    "S+equal": [0, *single],
    "equal": [0],
    "random1": [ix("random1")],
    "first5random": list(range(21, 26)),
    "local5": [1, 3, 5, 7, 9],
    "M53": fusion,
    "E16": list(map(ix, p["pools"]["E"])),
    "F58": range(58),
}
pools["E17"] = [*pools["E16"], ix("random1")]
for k in single:
    pools[names[k]] = [k]
sol = {}
folds = []
for label in [
    *pools,
    "M5",
    "M5_noCosHeavy",
    "G5",
    "G8",
    "G12",
    "G16",
    "B8",
    "B12",
    "B16",
]:
    winners = np.zeros(N, int)
    test = np.zeros(N)
    cost = np.zeros(N, int)
    for s in range(101, 106):
        fit = seeds != s
        if label in pools:
            b = pools[label]
        else:
            a = fusion if label.startswith("M") else range(58)
            if label == "M5_noCosHeavy":
                a = [k for k in fusion if alpha[k, 2] <= 0.20]
            anchor = (
                [0, ix("random1"), ix("Fisher"), ix("GW")]
                if label.startswith("B")
                else []
            )
            b = greedy(fit, a, int(label.split("_")[0][1:]), anchor)
        folds.append(
            {"pool": label, "excluded_seed": s, "rules": " ".join(names[j] for j in b)}
        )
        mask = ~fit
        winners[mask] = pick(b)[mask]
        test[mask] = cv(b)[mask]
        cost[mask] = unique(b)[mask]
    sol[label] = (winners, test, cost)
save("folds", folds)
S, Sc, Su = sol["S5"]
F, Fc, Fu = sol["F58"]
assert np.array_equal(F, choices)
single_sets = idx[:, single]


def novel(w):
    return (idx[I, w, None] != single_sets).all(1)


def summary(label, mask):
    w, c, u = sol[label]
    z = novel(w)
    diff = L[I, w] - L[I, S]
    H = held[I, w] - held[I, S]
    he = held[I, w] - held[:, 0]
    ok = mask & np.isfinite(H)
    good = mask & z & (diff < -1e-10)
    hz = good & np.isfinite(he)

    def avg(v, m=mask):
        return v[m].mean() if np.any(m) else None

    return {
        "pool": label,
        "n": mask.sum(),
        "unique": avg(u),
        "forwards": avg(4 * u * (u > 1)),
        "search_vs_S": avg(diff),
        "cv_vs_S": avg(c - Sc),
        "cv_vs_F": avg(c - Fc),
        "search_vs_F": avg(L[I, w] - L[I, F]),
        "wins_S": (mask & (diff < -1e-10)).sum(),
        "ties_S": (mask & (abs(diff) <= 1e-10)).sum(),
        "cvwins_S": (mask & (c < Sc - 1e-10)).sum(),
        "novel": (mask & z).sum(),
        "novel_better": good.sum(),
        "sameF": (mask & (idx[I, w] == idx[I, F])).sum(),
        "H_pairs": ok.sum(),
        "H_diff_pairs": (ok & (idx[I, w] != idx[I, S])).sum(),
        "H_vs_S": avg(H, ok),
        "H_wins": (ok & (H < -1e-10)).sum(),
        "H_losses": (ok & (H > 1e-10)).sum(),
        "held_novel_n": hz.sum(),
        "held_novel_vs_equal": avg(he, hz),
        "held_novel_beats_equal": (hz & (he < -1e-10)).sum(),
    }


res = [
    dict(seed=s, **summary(k, seeds == s if s else I >= 0))
    for s in [0, 101, 102, 103, 104, 105]
    for k in sol
]
save("summary", res)
diag = []
for label, (w, c, u) in sol.items():
    for i in I:
        j = w[i]
        diag.append(
            {
                "pool": label,
                "seed": seeds[i],
                "period": i % 100 + 1,
                "rule": names[j],
                "set_id": idx[i, j],
                "unique": u[i],
                "search": L[i, j],
                "cv": c[i],
                "held": held[i, j] if np.isfinite(held[i, j]) else "",
                "novel": idx[i, j] not in single_sets[i],
                "shared": shared[i, j],
            }
        )
save("states", diag)
# Matched structural budgets. Average over random orders independent of CE.
rng = np.random.default_rng(42)
eq = []
for label in ["S5", "M5", "G5", "first5random", "local5"]:
    for s in range(101, 106):
        m = seeds == s
        b = list(
            map(
                ix,
                next(
                    x["rules"]
                    for x in folds
                    if x["pool"] == label and x["excluded_seed"] == s
                ).split(),
            )
        )
        for i in I[m]:
            opts = list(dict.fromkeys(idx[i, b]))
            js = np.array([next(j for j in b if idx[i, j] == x) for x in opts])
            eq.append((label, i, js))

sizes = np.array([min(Su[i], sol["M5"][2][i]) for i in I])


# Use all equally likely subsets of k distinct sets. No data-dependent truncation.
def matched(label, other):
    sz = np.minimum(Su, sol[other][2])
    a = []
    for lab, i, js in eq:
        if lab != label:
            continue
        subsets = np.array(list(combinations(js, sz[i])))
        q = L[i, subsets].min(1).mean()
        t = train3[i, subsets].argmin(1)
        b = subsets[np.arange(len(subsets))[:, None], t]
        a.append([q, loss[i, b, np.arange(4)].mean()])
    return np.array(a)


matched_rows = []
for label in ["M5", "G5", "first5random", "local5"]:
    v = matched(label, label) - matched("S5", label)
    for s in [0, 101, 102, 103, 104, 105]:
        m = seeds == s if s else I >= 0
        matched_rows.append(
            {
                "pool": label,
                "seed": s,
                "mean_k": np.minimum(Su, sol[label][2])[m].mean(),
                "search_gap": v[m, 0].mean(),
                "cv_gap": v[m, 1].mean(),
                "median_cv": np.median(v[m, 1]),
                "cv_win": (v[m, 1] < -1e-10).sum(),
            }
        )
save("matched", matched_rows)


# Independent contribution: delete each rule, retain all other 57 rules.
contrib = []
for j, k in enumerate(names):
    b = [v for v in range(58) if v != j]
    w = pick(b)
    delta = L[I, w] - L[I, F]
    h = held[I, w] - held[I, F]
    changed = idx[I, w] != idx[I, F]
    contrib.append(
        {
            "rule": k,
            "cos_weight": alpha[j, 2],
            "wins": sum(F == j),
            "alone_best": sum(delta > 1e-10),
            "unique_structure": sum((idx == idx[:, j, None]).sum(1) == 1),
            "loo_search": delta.mean(),
            "loo_cv": (cv(b) - Fc).mean(),
            "held_n": sum(changed & np.isfinite(h)),
            "held_sum": np.nansum(h[changed]),
            "standalone_median": np.median(L[:, j] - L[:, 0]),
            "shared_periods": sum(shared[:, j] > 0),
            "single_wins": sum(S == j),
        }
    )
save("contribution", contrib)
# Untrained fixed subsets, uniform draw without replacement within each pool.
rng = np.random.default_rng(42)
rand = []
for t in range(1000):
    b = sorted(rng.choice(fusion, 5, replace=False))
    v = cv(b) - Sc
    rand.append(
        {
            "draw": t,
            "rules": " ".join(names[k] for k in b),
            "cv_delta": v.mean(),
            "search_delta": (L[I, pick(b)] - L[I, S]).mean(),
            "all_seeds": all(v[seeds == s].mean() < 0 for s in np.unique(seeds)),
        }
    )
save("random5", rand)
# Score-only counterfactual. Respect singleton protection and committed IDs.
import importlib.util

spec = importlib.util.spec_from_file_location(
    "sel",
    Path(__file__).resolve().parents[1] / "only_train_once/optimizer/selection.py",
)
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
counter = []
for s in np.unique(seeds):
    d = Path("full") / str(s) / "F/diagnostics"
    layers = json.loads((d / "zo.jsonl").read_bytes().splitlines()[0])["layers"]
    groups = [{"global_start_idx": x["start"], "num_groups": x["size"]} for x in layers]
    files = sorted((d / "scores").glob("*.npz"))
    assert len(files) == 100
    for i, file in zip(I[seeds == s], files):
        with np.load(file) as a:
            used = a["used"].tolist()
            raw = np.stack(
                [
                    a[k]
                    for k in (
                        "l1_avg_magnitude",
                        "rms_magnitude",
                        "cosine_similarity",
                        "fisher",
                        "grad_weight_product",
                    )
                ]
            )
        assert len(used) == (i % 100 * 1064 + 50) // 100
        active = np.ones(raw.shape[1], bool)
        active[used] = False
        c = raw[2, active]
        ids = gids[i]

        def plan(w, raw=raw, groups=groups, used=used, ids=ids):
            scores = sum(raw[j] * float(z) for j, z in enumerate(w))
            return tuple(
                sorted(sel.select(scores, groups, used, len(ids[0]), 1).selected)
            )

        assert plan(alpha[55]) == ids[idx[i, 55]]
        for j in {0, F[i]}:
            w = alpha[j].copy()
            before = plan(w)
            assert before == ids[idx[i, j]]
            if w[2] >= 1:
                continue
            w[2] = 0
            after = plan(w / w.sum())
            other = next((k for k in range(58) if ids[idx[i, k]] == after), None)
            counter.append(
                {
                    "seed": s,
                    "period": i % 100 + 1,
                    "role": "equal" if j == 0 else "winner",
                    "rule": names[j],
                    "cos_cv": c.std() / c.mean(),
                    "cos_weight": alpha[j, 2],
                    "swaps": len(set(before) - set(after)),
                    "matched": other is not None,
                    "delta": L[i, other] - L[i, j] if other is not None else "",
                    "held_delta": held[i, other] - held[i, j]
                    if other is not None and np.isfinite(held[i, other])
                    else "",
                }
            )
save("cos_removal", counter)
# Proposals fitted to all states, not tested on the same data.
recommend = []
for label in ("G5", "M5", "B8", "B12", "B16"):
    base = [0, ix("random1"), ix("Fisher"), ix("GW")] if label.startswith("B") else []
    rules = greedy(
        I, fusion if label.startswith("M") else range(58), int(label[1:]), base
    )
    recommend.append(
        {
            "pool": label,
            "selection_order": " ".join(names[k] for k in rules),
            "deployment_order": " ".join(names[k] for k in sorted(rules)),
        }
    )
save("proposals", recommend)

# Novelty defined before looking at the fourth batch.
novelcv = []
for label in ("M5", "first5random", "F58", "B12", "E16"):
    for s in np.unique(seeds):
        b = sorted(
            ix(z)
            for z in next(
                x["rules"]
                for x in folds
                if x["pool"] == label and x["excluded_seed"] == s
            ).split()
        )
        for i in I[seeds == s]:
            for t in range(4):
                j = b[train3[i, b, t].argmin()]
                l = single[train3[i, single, t].argmin()]
                novelcv.append(
                    {
                        "pool": label,
                        "seed": s,
                        "period": i % 100 + 1,
                        "fold": t,
                        "novel": int(idx[i, j] not in single_sets[i]),
                        "strict": int(train3[i, j, t] < train3[i, l, t] - 1e-10),
                        "delta": loss[i, j, t] - loss[i, l, t],
                        "vs_fixed": loss[i, j, t] - loss[i, ix("random1"), t],
                    }
                )
save("novel_cv", novelcv)
