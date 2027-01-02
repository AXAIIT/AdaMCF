"""Offline only. From output/search_scale run python ../natural56_analysis/phase15/scale.py."""

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


src = Path("../local_grid_results")
ref = {
    (int(t["depth"]), int(t["seed"]), t["tag"], int(t["period"]), t["method"]): t
    for t in csv.DictReader((src / "states.csv").open(encoding="utf-8-sig"))
}
rng = np.random.default_rng(42)
# Four balanced orders per starting microbatch. Preserve all 500-image strata.
orders = []
for _ in range(4):
    blocks = rng.permutation(10)
    for start in range(10):
        b = np.roll(blocks, start)
        for offset in range(4):
            orders.append(
                np.concatenate([4 * k + np.roll(np.arange(4), -offset) for k in b])
            )
orders = np.array(orders)
random = np.stack([rng.permutation(40) for j in range(80)])
np.savez("orders.npz", balanced=orders, shuffled=random)
N = [1, 2, 4, 8, 20, 40]
for n in N:
    assert np.ptp(np.bincount(orders[:, :n].ravel())) == 0
combos = {n: np.array(list(combinations(range(10), n // 4))) for n in N if n >= 4}
results = []
tests = []
events = []
schedules = {}
for p in sorted((src / "raw").glob("*_*_*.json")):
    r = json.loads(p.read_bytes())
    dep, seed, tag, period = [r[k] for k in ("depth", "seed", "tag", "period")]
    meta = {"depth": dep, "seed": seed, "tag": tag, "period": period}
    w = r["weights"]
    idx = r["mapping"]
    alpha = {round(a[1] * 10): idx[j] for j, a in enumerate(w) if a[0] == 0}
    e = alpha[5]
    bank = {
        "C": [6],
        "D": [4],
        "E": [5],
        "G2": [6, 4],
        "G3": [4, 5, 6],
        "G5": range(3, 8),
        "G11": range(11),
        "G21": None,
    }
    l = np.array(r["losses"])
    assert l.shape == (len(r["plans"]), 80) and np.isfinite(l).all()
    y = l[:, 60:].mean(1)
    h = l[:, 40:60].mean(1)
    acc = np.array(r["correct"])[:, 15:].mean(1) / 5

    def means(order, l=l):
        z = np.cumsum(l[:, order], axis=2)
        return {n: z[:, :, n - 1].T / n for n in N}

    M = means(orders)
    R = means(random)
    blocks500 = l[:, :40].reshape(len(l), 10, 4).mean(2)
    exact = {n: blocks500[:, combos[n]].mean(2).T for n in combos}
    exact[1] = l[:, :40].T
    exact[2] = (
        l[
            :,
            np.array(
                [
                    pair
                    for a in range(0, 40, 4)
                    for pair in combinations(range(a, a + 4), 2)
                ]
            ),
        ]
        .mean(2)
        .T
    )
    assert [len(exact[n]) for n in N] == [40, 60, 10, 45, 252, 1]
    B = np.arange(len(orders))
    repeat_pool = {}
    for method, grid in bank.items():
        nominal = idx[:21] if grid is None else [alpha[j] for j in grid]
        pool = np.array(list(dict.fromkeys(nominal)))
        k = len(pool)
        repeat_pool[method] = pool
        scores = {n: M[n][:, pool] for n in N}
        full = l[pool, :40].mean(1).argmin()
        assert np.all(scores[40].argmin(1) == full)
        v = y[pool]
        baseline = ref[dep, seed, tag, period, method]
        oracle = v.min()
        ranks = 1 + (v[:, None] > v[None, :]).sum(1)
        hasL = np.array(
            [all(w[j][0] > 0 for j in range(21) if idx[j] == q) for q in pool]
        )
        if method != "G21":
            hasL[:] = False

        def record(
            policy,
            j,
            cost,
            stop,
            eliminated,
            *,
            pool=pool,
            meta=meta,
            method=method,
            k=k,
            full=full,
            v=v,
            oracle=oracle,
            ranks=ranks,
            y=y,
            e=e,
            h=h,
            acc=acc,
            hasL=hasL,
        ):
            pick = pool[j]
            return dict(
                **meta,
                method=method,
                policy=policy,
                k=k,
                cost=np.mean(cost),
                stop=np.mean(stop),
                match=np.mean(j == full),
                lost=np.mean(eliminated),
                hit=np.mean(v[j] == oracle),
                rank=ranks[j].mean(),
                regret=np.mean(v[j] - oracle),
                oracle=oracle - y[e],
                val=np.mean(y[pick] - y[e]),
                diag=np.mean(h[pick] - h[e]),
                top=np.mean(acc[pick] - acc[e]),
                damage=np.mean(y[pick] - y[0]),
                worse=np.mean(y[pick] > y[e]),
                harm=np.mean(y[pick] - y[e] > 0.005),
                excess=np.mean(v[j] - v[full]),
                l1only=np.mean(hasL[j]),
                l1part=np.mean((v[j] - y[e]) * hasL[j]),
                disagree=1 - np.sum((np.bincount(j) / len(j)) ** 2),
            )

        for n in N:
            fixed = exact[n][:, pool]
            j = fixed.argmin(1)
            cost = k * n * 125 if k > 1 else 0
            q = record(str(n * 125), j, cost, 125 * n if k > 1 else 0, False)
            q["search"] = (fixed[np.arange(len(j)), j] - exact[n][:, e]).mean()
            q["shuffled"] = np.mean(v[R[n][:, pool].argmin(1)] - y[e])
            if n in [4, 40]:
                assert (
                    abs(q["val"] - float(baseline["gap" if n == 4 else "all_gap"]))
                    < 1e-10
                )
            if n == 4:
                assert abs(q["diag"] - float(baseline["diag_gap"])) < 1e-10
            if method == "G21":
                q["beats_G11_oracle"] = np.mean(v[j] < y[repeat_pool["G11"]].min())
                other = repeat_pool["G11"]
                q["exclusive"] = np.mean(~np.isin(pool[j], other))
                q["exclusive_gap"] = np.mean(np.minimum(0, v[j] - y[other].min()))
            else:
                q["beats_G11_oracle"] = 0.0
                q["exclusive"] = 0.0
                q["exclusive_gap"] = 0.0
            if k > 1 and v.max() > v.min():

                def centered_rank(z):
                    a = z[:, :, None] - z[:, None, :]
                    return (a > 0).sum(2) + 0.5 * (a == 0).sum(2) - z.shape[1] / 2

                xv = centered_rank(fixed)
                yv = centered_rank(v[None, :])[0]
                good = np.linalg.norm(xv, axis=1) > 0
                q["rho"] = (
                    float(
                        np.mean(
                            xv[good]
                            @ yv
                            / (np.linalg.norm(xv[good], axis=1) * np.linalg.norm(yv))
                        )
                    )
                    if good.any()
                    else 0.0
                )
                q["valid"] = int(good.any())
            else:
                q["rho"] = q["valid"] = 0
            results.append(q)
        if grid is not None and len(grid) == 1:
            continue
        for mode, stages, limits, rule in [
            ("cap1", [1, 2, 4, 8], [0.5, 0.5, 0.5], 0),
            ("cap2", [2, 4, 8], [0.5, 0.5], 0),
            ("cap3", [4, 8, 20], [0.5, 0.5], 0),
            ("stable", [4, 8, 20, 40], [], 1),
            ("strict", [4, 8, 20, 40], [], 2),
            ("half", [4, 8, 20, 40], [0.5, 0.5, 0.5], 0),
            ("short", [4, 8, 20, 40], [5, 3, 2], 0),
            ("two", [4, 40], [2], 0),
            ("hybrid", [4, 8, 20, 40], [0.5, 0.5, 0.5], 2),
            ("late", [8, 20, 40], [0.5, 0.5], 0),
            ("early", [1, 2, 4, 8, 20, 40], [0.5, 0.5, 0.5, 0.5, 0.5], 0),
        ]:
            schedules[mode] = [stages, limits, rule]
            live = np.ones((len(B), k), bool)
            stopped = np.zeros(len(B), int)
            cost = np.zeros(len(B), int)
            prev = 0
            last = -1
            winner = np.zeros(len(B), int)
            for step, n in enumerate(stages):
                active = stopped == 0
                cost += active * live.sum(1) * (k > 1) * (n - prev) * 125
                score = np.where(live, scores[n], np.inf)
                j = score.argmin(1)
                if step == len(stages) - 1 or k == 1:
                    done = active
                else:
                    done = np.zeros(len(B), bool)
                    if rule and step > 0:
                        done = active & (last == j)
                        if rule == 2:
                            inc = (scores[n] * n - scores[prev] * prev) / (n - prev)
                            done &= np.where(live, inc, np.inf).argmin(1) == j
                    if limits:
                        size = limits[step]
                        num = live.sum(1)
                        keep = np.maximum(2, np.ceil(num * size)) if size < 1 else size
                        live[active & ~done] &= (
                            np.argsort(np.argsort(score, axis=1, kind="stable"), axis=1)
                            < np.broadcast_to(keep, (len(B),))[:, None]
                        )[active & ~done]
                stopped[done] = n * 125
                winner[done] = j[done]
                last = j
                prev = n
                if np.all(stopped):
                    break
            assert np.all(stopped) and np.all(cost <= 5000 * k)
            q = record(mode, winner, cost, stopped if k > 1 else 0, ~live[:, full])
            q.update(
                {
                    f"stop{n * 125}": np.mean(stopped == n * 125) if k > 1 else 0
                    for n in N
                }
            )
            live2 = np.ones((len(random), k), bool)
            costs2 = np.zeros(len(random))
            previous = 0
            if mode in ("half", "late", "cap1", "cap2", "cap3"):
                for step, n in enumerate(stages):
                    costs2 += (n - previous) * 125 * live2.sum(1) * (k > 1)
                    cand = np.where(live2, R[n][:, pool], np.inf)
                    if n < stages[-1]:
                        keep = np.maximum(2, np.ceil(live2.sum(1) / 2))
                        live2 &= (
                            np.argsort(np.argsort(cand, axis=1, kind="stable"), axis=1)
                            < keep[:, None]
                        )
                    previous = n
                q["shuffle_val"] = np.mean(v[cand.argmin(1)] - y[e])
                q["shuffle_match"] = np.mean(cand.argmin(1) == full)
                assert np.isclose(q["cost"], costs2.mean())
            else:
                q["shuffle_val"] = q["shuffle_match"] = np.nan
            tests.append(q)
        if method == "G21":
            a = scores[4].argmin(1)
            events.append(
                dict(
                    **meta,
                    full_ids=str(r["plans"][pool[full]]),
                    full_exclusive_L1=int(hasL[full]),
                    gap500=(v[a] - y[e]).mean(),
                    gap5000=v[full] - y[e],
                    gain=(v[a] - v[full]).mean(),
                    diag_gain=(h[pool[a]] - h[pool[full]]).mean(),
                    same=np.mean(a == full),
                )
            )
assert len(results) == 300 * 8 * 6
save("by_state", results)
save("sequential", tests)
save("events", events)
Path("schedules.json").write_text(json.dumps(schedules, indent=2))
print(
    "Replayed", len(results), "fixed and", len(tests), "sequential state-policy pairs"
)


def groups(r):
    tag = r["tag"]
    if r["depth"] == 110:
        return ["110", "110_" + tag]
    if tag in ("C", "S"):
        return ["old_" + tag]
    return [
        "56",
        "56_" + ("G21" if tag == "G21" else tag[0]),
        "56_p" + str((r["period"] - 1) // 20 + 1),
        "56tag_" + tag,
    ]


tables = []
perseed = []
for rows, name in [(results, "fixed"), (tests, "adaptive")]:
    agg = defaultdict(list)
    for t in rows:
        for g in groups(t):
            agg[g, t["method"], t["policy"]].append(t)
    out = []
    for (g, m, p), rs in agg.items():
        fields = list(rs[0])[6:]
        a = np.array([[r[k] for k in fields] for r in rs])
        means = []
        for seed in sorted({r["seed"] for r in rs}):
            b = a[[r["seed"] == seed for r in rs]].mean(0)
            means.append(b)
            perseed.append(
                dict(group=g, method=m, policy=p, seed=seed, **dict(zip(fields, b)))
            )
        assert np.allclose(np.mean(means, 0), a.mean(0), equal_nan=True)
        q = dict(group=g, method=m, policy=p, n=len(rs), **dict(zip(fields, a.mean(0))))
        if "rho" in q:
            q["rho_valid_only"] = q["rho"] / q["valid"] if q["valid"] else ""
        if m.startswith("G"):
            q["saving"] = 1 - q["cost"] / np.mean(
                [r["k"] * 5000 if r["k"] > 1 else 0 for r in rs]
            )
        else:
            q["saving"] = 0
        q["seed_wins"] = sum(b[fields.index("val")] < -1e-12 for b in means)
        out.append(q)
    save(name, out)
    tables.extend(out)
save(
    "seeds",
    [
        {
            k: t[k]
            for k in perseed[0]
            if k in t
            and k
            not in (
                "shuffled",
                "search",
                "exclusive",
                "exclusive_gap",
                "beats_G11_oracle",
            )
        }
        for t in perseed
    ],
)
