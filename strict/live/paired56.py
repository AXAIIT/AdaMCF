"""Audit only strict experiment outputs, including all pre-/post-projection proposals."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from budget56 import ARMS, KEY, project, require
from guard import DENSE, possible, resources, widths, within

require()
root = Path("../multi56_results")
p11 = Path("../phase11_seed42/full/56")


def read(d, k):
    return json.loads((d / (k + ".json")).read_bytes())


def rows(d, k):
    return list(map(json.loads, (d / (k + ".jsonl")).read_bytes().splitlines()))


def save(name, data):
    with (root / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def rank(s, used, layers, q):
    valid = set(range(1072)) - used
    for g in layers:
        free = valid.intersection(range(g["start"], g["start"] + g["size"]))
        if free:
            valid.remove(max(free, key=lambda j: (s[j], j)))
    return tuple(sorted(sorted(valid, key=lambda j: (s[j], j))[:q]))


def win(v):
    return {
        "wins": sum(x > 1e-6 for x in v),
        "ties": sum(abs(x) <= 1e-6 for x in v),
        "losses": sum(x < -1e-6 for x in v),
    }


curves = []
periods = []
candidates = []
comparisons = []
summary = []
pairs = []
history = {}
import hashlib
from itertools import product
from statistics import stdev

seeds = [0, 1, 2, 42, 123]
hashes = set()
masks = {}
for seed, arm in product(seeds, ARMS):
    aroot = Path("../live56_results/full") if seed == 42 else root / "full" / str(seed)
    d = aroot / arm
    assert (d / "status").read_text() == "PASSED"
    meta = read(d, "meta")
    ref = read(p11 / arm, "meta")
    assert (
        meta["checkpoint"] == ref["checkpoint"]
        and meta["weights"] == ref["weights"]
        and meta["seed"] == seed
    )
    assert not meta["smoke"] and meta["dense"]["top1"] == 93.27
    with np.load(d / "ids.npz") as a, np.load(aroot / "A" / "ids.npz") as b:
        assert all(np.array_equal(a[k], b[k]) for k in b.files)
        assert np.array_equal(
            np.sort(np.concatenate([a[k].ravel() for k in a.files])), np.arange(50000)
        )
        hashes.add(hashlib.sha256(a["train"].tobytes()).hexdigest())
    es = rows(d, "epochs")
    warm = rows(aroot / "A", "epochs")
    assert all(abs(x["loss"] - y["loss"]) < 1e-5 for x, y in zip(es[:5], warm[:5]))
    ps = rows(d, "periods")
    assert len(es) == 405 and len(ps) == 100

    weights = meta["weights"]
    used = set()
    prev = None
    for i, r in enumerate(ps):
        with np.load(d / f"scores/{i:03d}.npz") as f:
            assert sorted(used) == sorted(f["used"].tolist())
            z = f["z"]
        q = r["quota"]
        assert r["verified"] and r["period"] == i + 1 and q in (5, 6)
        cache = {}
        sets = r["sets"]
        raw = [sets[j] for j in r["raw_map"]]
        fixed = [sets[j] for j in r["map"]]
        assert len(raw) == len(fixed) == len(weights)
        j = r["winner"]
        n = r["native"]
        assert n == int(np.argmin([sum(x["search"]) for x in raw]))
        assert j == int(np.argmin([sum(x["search"]) for x in fixed]))
        assert fixed[j]["ids"] == r["chosen"] and r["alpha"] == weights[j]
        assert len(used.intersection(r["chosen"])) == 0
        for k, w in enumerate(weights):
            scores = np.array(w, np.float32) @ z
            plan = rank(scores, used, meta["layers"], q)
            assert list(plan) == raw[k]["ids"]
            assert list(project(used, plan, scores, cache)) == fixed[k]["ids"]
            candidates.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "period": i + 1,
                    "candidate": k,
                    "weights": str(w),
                    "native": int(k == n),
                    "winner": int(k == j),
                    "raw_ids": str(raw[k]["ids"]),
                    "fixed_ids": str(fixed[k]["ids"]),
                    "raw_search": mean(raw[k]["search"]),
                    "fixed_search": mean(fixed[k]["search"]),
                    "raw_diag": mean(raw[k]["held"]),
                    "fixed_diag": mean(fixed[k]["held"]),
                    "swaps": len(set(raw[k]["ids"]) - set(fixed[k]["ids"])),
                }
            )
        used.update(r["chosen"])
        w = widths(used)
        assert len(used) == (536 * (i + 1) + 50) // 100 and w.tolist() == r["widths"]
        assert possible(w, KEY) and resources(w).tolist() == [r["flops"], r["params"]]
        ce = mean(fixed[j]["held"])
        correction = mean(fixed[n]["held"]) - mean(raw[n]["held"])
        change = ce - mean(fixed[n]["held"])
        assert abs(change + correction - r["delta_ce"]) < 1e-9
        if arm == "G21":
            refs = {a: sets[r["references"][a]] for a in "ABC"}
            refs["S"] = min(
                [v for alpha, v in zip(weights, fixed) if max(alpha) == 1],
                key=lambda x: sum(x["search"]),
            )
            for a, v in refs.items():
                comparisons.append(
                    {
                        "period": i + 1,
                        "seed": seed,
                        "baseline": a,
                        "gap": ce - mean(v["held"]),
                        "swaps": len(set(r["chosen"]) - set(v["ids"])),
                    }
                )
        periods.append(
            dict(
                seed=seed,
                arm=arm,
                period=i + 1,
                alpha=str(weights[j]),
                native_alpha=str(weights[n]),
                changed=int(r["changed_groups"] > 0),
                effective=int(prev is not None and fixed[prev]["ids"] != r["chosen"]),
                stage2=w[9],
                stage3=w[18],
                damage=ce - mean(r["base"]),
                repair_ce=correction,
                reselect_ce=change,
                **{
                    k: r[k]
                    for k in [
                        "guard_s",
                        "decision_s",
                        "diagnostic_s",
                        "raw_unique",
                        "viable",
                        "unique",
                        "changed_weights",
                        "changed_groups",
                        "native_repair",
                        "flops",
                        "params",
                        "delta_ce",
                        "search_fw",
                        "extra_fw",
                    ]
                },
            )
        )
        prev = j
    pr = read(d, "pruned")
    th = read(d, "thop")
    final = read(d, "final")
    assert (
        within(w, KEY)
        and sorted(used) == pr["selected"]
        and pr["check"]["different"] == 0
    )
    assert list(map(len, pr["widths"])) == w.tolist()
    assert np.array_equal(
        resources(w), [th["compact"]["flops"], th["compact"]["params"]]
    )
    assert np.array_equal(DENSE, [th["dense"]["flops"], th["dense"]["params"]])
    ft = es[105:]
    t = [r["test"]["top1"] for r in ft]
    history[seed, arm] = t
    masks[seed, arm] = used
    assert (
        len(t) == 300
        and max(t) == final["best"]
        and t[-1] == final["last"]
        and t.index(max(t)) + 1 == final["best_epoch"]
    )
    for i, r in enumerate(ft):
        assert (
            r["epoch"] == i + 1
            and r["steps"] == 391
            and r["n"] == 50000
            and abs(r["lr"] - 0.015 * (1 + math.cos(math.pi * i / 300))) < 1e-10
        )
        curves.append(
            {
                "seed": seed,
                "arm": arm,
                "epoch": i + 1,
                "lr": r["lr"],
                "train_loss": r["loss"],
                "test_loss": r["test"]["loss"],
                "top1": t[i],
                "seconds": r["seconds"],
            }
        )
    rr = periods[-100:]
    diff = [x for x in rr if x["changed"]]
    summary.append(
        dict(
            seed=seed,
            arm=arm,
            flops=th["flops_cut"],
            params=th["params_cut"],
            pre=pr["pruned"]["top1"],
            best=max(t),
            epoch=t.index(max(t)) + 1,
            last=t[-1],
            tail10=mean(t[-10:]),
            tail50=mean(t[-50:]),
            first=diff[0]["period"] if diff else None,
            events=len(diff),
            blocked=sum(x["viable"] == 0 for x in rr),
            impact=mean(x["delta_ce"] for x in diff) if diff else 0,
            stage2=w[9],
            stage3=w[18],
            min_width=min(w),
            wall_s=final["wall_s"],
            **{
                k: sum(x[k] for x in rr)
                for k in [
                    "effective",
                    "changed_groups",
                    "changed_weights",
                    "native_repair",
                    "guard_s",
                    "decision_s",
                    "search_fw",
                    "raw_unique",
                    "viable",
                    "unique",
                ]
            },
        )
    )
for k in ["flops", "params"]:
    assert max(x[k] for x in summary) - min(x[k] for x in summary) <= 0.5

assert len(hashes) == 5
assert all(
    "seed" in r for v in [periods, curves, summary, candidates, comparisons] for r in v
)
metrics = [
    "pre",
    "best",
    "last",
    "tail10",
    "tail50",
    "flops",
    "params",
    "events",
    "blocked",
    "changed_groups",
    "decision_s",
    "guard_s",
    "impact",
]


def estimate(v):
    v = [round(float(x), 9) for x in v]
    mu = mean(v)
    sd = stdev(v)
    margin = 2.7764451051977987 * sd / math.sqrt(5)
    flips = [
        sum(x * b for x, b in zip(v, signs))
        for signs in product([-1, 1], repeat=len(v))
    ]
    return dict(
        avg=mu,
        sd=sd,
        lo=mu - margin,
        hi=mu + margin,
        p=sum(abs(y) >= abs(sum(v)) - 1e-8 for y in flips) / len(flips),
        new4=mean(x for x, s in zip(v, seeds) if s != 42),
        **win(v),
    )


def get(a, k):
    return [r[k] for r in summary if r["arm"] == a]


overall = []
stats = []
structure = []
for a in ARMS:
    row = {"arm": a}
    for k in metrics:
        v = get(a, k)
        row[k] = mean(v)
        row[k + "_sd"] = stdev([float(t) for t in v])
    overall.append(row)
    if a == "G21":
        continue
    for k in ["pre", "best", "last", "tail10", "tail50", "flops", "params"]:
        delta = [x - y for x, y in zip(get("G21", k), get(a, k))]
        stats.append(dict(baseline=a, metric=k, **estimate(delta)))
    for seed in seeds:
        u = masks[seed, "G21"]
        v = masks[seed, a]
        x = widths(u)
        y = widths(v)
        c = [r for r in comparisons if r["seed"] == seed and r["baseline"] == a]
        structure.append(
            dict(
                seed=seed,
                baseline=a,
                shared=len(u & v),
                overlap=len(u & v) / 536,
                width_L1=sum(abs(x[:27] - y[:27])),
                diag=mean(r["gap"] for r in c),
                different=sum(r["swaps"] > 0 for r in c),
                **win([-r["gap"] for r in c]),
            )
        )
        for lo, hi in [
            (1, 100),
            (101, 200),
            (201, 250),
            (251, 300),
            (291, 300),
            (1, 300),
        ]:
            delta = [
                round(x - y, 6)
                for x, y in zip(
                    history[seed, "G21"][lo - 1 : hi], history[seed, a][lo - 1 : hi]
                )
            ]
            pairs.append(
                dict(
                    seed=seed,
                    baseline=a,
                    start=lo,
                    end=hi,
                    gap=mean(delta),
                    **win(delta),
                )
            )
for k, v in [
    ("results", summary),
    ("periods", periods),
    ("candidates", candidates),
    ("curves", curves),
    ("comparisons", comparisons),
    ("pairs", pairs),
    ("stats", stats),
    ("overall", overall),
    ("structure", structure),
]:
    save(k, v)
    print(k, len(v))
