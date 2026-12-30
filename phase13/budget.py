"""Exact static budget audit. Run in output/phase13_seed42. No training."""

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from cost56 import profile

out = Path("budget")
out.mkdir(exist_ok=True)


def save(name, data):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def read(d, k):
    return json.loads((d / (k + ".json")).read_bytes())


def aggregate(w):
    return np.array(
        [sum(w[:9]), w[9], sum(w[10:18]), w[18], sum(w[19:27])], dtype=np.int64
    )


def cost(x, outputs):
    # Exact resource coefficients by internal group type, conditional on shared masks.
    a, b, c = outputs
    p = np.array([18 * a, 9 * (a + b), 18 * b, 9 * (b + c), 18 * c], np.int64)
    area = np.array([1024, 256, 256, 64, 64])
    return np.array(
        [
            2 * 1024 * (27 * a + 4 * a) + 72 * (1024 * a + 256 * b + 64 * c) + 20 * c,
            29 * a + 18 * (a + b + c) + 10 * c + 10,
        ]
    ) + x @ np.stack([(2 * p + 8) * area, p + 2], axis=1)


def resource(w):
    u = profile(w)
    v = np.array([u["flops"], u["params"]])
    assert np.array_equal(v, cost(aggregate(w), w[-3:]))
    return v


sizes = [16] * 9 + [32] * 9 + [64] * 9 + [16, 32, 64]
dense = resource(sizes)
target = resource(
    list(map(len, read(Path("../phase12_seed42/full/FT21"), "pruned")["widths"]))
)


def cuts(v):
    return (1 - v / dense) * 100


@lru_cache(None)
def feasible(outputs):
    # Enumerate stage 1 and the two transition widths. Bound stage 2 interior
    # by inverting both linear resource inequalities; stage 3 follows from the sum.
    total = 536 - outputs[-1]
    x, y, z = np.mgrid[9:145, 1:33, 1:65].reshape(3, -1)
    start = np.column_stack([x, y, x * 0, z, total - x - y - z])
    basis = cost(start, outputs)
    delta = cost(np.array([0, 0, 1, 0, -1]), outputs) - cost(
        np.zeros(5, dtype=int), outputs
    )
    assert delta[0] > 0 and delta[1] < 0
    lower = np.maximum(8, start[:, 4] - 512)
    upper = np.minimum(256, start[:, 4] - 8)
    tolerance = dense // 100
    for j in range(2):
        l = target[j] - tolerance[j] - basis[:, j]
        h = target[j] + tolerance[j] - basis[:, j]
        if delta[j] < 0:
            l, h = h, l
        lower = np.maximum(lower, -((-l) // delta[j]))
        upper = np.minimum(upper, h // delta[j])
    n = np.maximum(0, upper - lower + 1)
    idx = np.repeat(np.arange(len(n)), n)
    t = lower[idx] + np.arange(len(idx)) - (n.cumsum() - n)[idx]
    pool = start[idx]
    pool[:, 2] += t
    pool[:, 4] -= t
    vals = cost(pool, outputs)
    gaps = (target - vals) / dense * 100
    assert (np.abs(gaps) <= 1).all()
    return pool, gaps


def widths(removed, layers):
    return [
        g["size"] - sum(i in removed for i in range(g["start"], g["start"] + g["size"]))
        for g in layers
    ]


def stages(x):
    return [x[0], x[1] + x[2], x[3] + x[4]]


records = []
summary = []
reach = []
witness = []
details = []
points = []
for arm in ["A", "B", "C", "S", "G21", "G66", "A5", "C5", "S5", "D5"]:
    d = Path("five/full" if arm.endswith("5") else "../phase11_seed42/full/56", arm)
    layers = read(d, "meta")["layers"]
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    assert len(ps) == 100
    used = set()
    W = [sizes]
    F = [dense]
    sets = [set()]
    for t, r in enumerate(ps, 1):
        used.update(r["chosen"])
        w = widths(used, layers)
        assert (
            len(used) == (t * 536 + 50) // 100
            and r["period"] == t
            and r["verified"]
            and w == r["widths"]
            and min(w) > 0
        )
        W.append(w)
        sets.append(used.copy())
        v = resource(w)
        assert (v < F[-1]).all()
        F.append(v)
        a, b = cuts(v)
        records.append(
            dict(
                arm=arm,
                period=t,
                deleted=len(used),
                FLOPs=v[0],
                params=v[1],
                Fcut=a,
                Pcut=b,
                dF=a - cuts(F[-2])[0],
                dP=b - cuts(F[-2])[1],
                widths=str(w),
                **{k: v for k, v in profile(w).items() if k not in ("flops", "params")},
            )
        )
    th = read(
        Path("five/full") / arm
        if arm.endswith("5")
        else Path("../phase12_seed42/full") / ("FT" + arm[1:])
        if arm.startswith("G")
        else Path("refit/full") / ("FT" + arm),
        "thop",
    )
    for k, v in [("dense", dense), ("compact", F[-1])]:
        assert th[k] == {"flops": v[0], "params": v[1]}
    assert sorted(used) == read(d, "pruned")["selected"]
    gaps = cuts(np.array(F)) - cuts(target)
    dist = np.abs(gaps).max(axis=1)
    i = dist.argmin()
    row = {
        "arm": arm,
        "nearest": i,
        "groups": len(sets[i]),
        "Fcut": cuts(F[i])[0],
        "Pcut": cuts(F[i])[1],
        "errF": gaps[i, 0],
        "errP": gaps[i, 1],
        "worst": dist[i],
        "hits_half": int(sum(dist <= 0.5)),
    }
    for j, k in enumerate(["F", "P"]):
        hit = np.flatnonzero(gaps[:, j] >= -1e-10)
        row[k + "first"] = hit[0] if len(hit) else None
        row[k + "groups"] = len(sets[hit[0]]) if len(hit) else None
        row[k + "near"] = int(abs(gaps[:, j]).argmin())
        row[k + "best_abs"] = min(abs(gaps[:, j]))
    summary.append(row)
    for t in [25, 50, 75, 90, 95, 100]:
        points.append({"arm": arm, "t": t, "F": cuts(F[t])[0], "P": cuts(F[t])[1]})
    outputs = tuple(W[-1][-3:])
    pool, g = feasible(outputs)
    X = np.array([aggregate(w) for w in W])
    for tol in [0, 0.1, 0.3, 0.5, 1]:
        okay = np.abs(g).max(axis=1) <= tol
        possible = pool[okay]
        if not len(possible):
            continue
        last = next(
            t for t in range(100, -1, -1) if np.any((possible <= X[t]).all(axis=1))
        )

        def optimum(prefix, possible=possible, X=X, filtered=g[okay]):
            ok = (possible <= X[prefix]).all(axis=1)
            x = possible[ok]
            gg = filtered[ok]
            swaps = np.maximum(x - X[-1], 0).sum(axis=1)
            ix = np.lexsort((abs(gg).max(axis=1), swaps))[0]
            return x[ix], gg[ix], swaps[ix]

        best, delta, m = optimum(0)
        late, ld, lm = optimum(last)
        nearest = possible[np.maximum(possible - X[-1], 0).sum(axis=1) == m]
        minlast = next(
            t for t in range(last, -1, -1) if np.any((nearest <= X[t]).all(axis=1))
        )
        best, delta, m = optimum(minlast)
        reach.append(
            {
                "arm": arm,
                "tol": tol,
                "patterns": len(possible),
                "first_step_min": None,
                "prefix_plus_one": None,
                "prefix_min_edits": minlast,
                "last": last,
                "edits": m,
                "late_edits": lm,
                "errF": delta[0],
                "errP": delta[1],
                "before": str(list(map(int, stages(X[-1])))),
                "after": str(list(map(int, stages(best)))),
                "late_after": str(list(map(int, stages(late)))),
                "lateF": ld[0],
                "lateP": ld[1],
            }
        )
        if tol != 0.5:
            continue
        # At the first blocked step, an endpoint below the previous width
        # vector permits the original prefix. Excess in each bucket must be
        # restored within this step. Fill those slots in any other slack bucket.
        if last < 100:
            viable = possible[(possible <= X[last]).all(axis=1)]
            first = int(np.maximum(viable - X[last + 1], 0).sum(axis=1).min())
            assert 1 <= first <= ps[last]["quota"]
        else:
            first = 0
        reach[-1]["first_step_min"] = first
        near = possible[np.maximum(possible - X[-1], 0).sum(axis=1) <= m + 1]
        reach[-1]["prefix_plus_one"] = next(
            t for t in range(last, -1, -1) if np.any((near <= X[t]).all(axis=1))
        )
        when = {gid: t for t, r in enumerate(ps) for gid in r["chosen"]}
        with np.load(d / "scores/099.npz") as f:
            priority = np.asarray(ps[-1]["alpha"], np.float32) @ f["z"]
        for prefix, goal in [(minlast, best), (last, late)]:
            # Structural witnesses only: undo latest deletions and fill from
            # survivors with lowest final recorded score, keeping one per layer.
            sel = used.copy()
            for lo, hi, change in zip(
                [0, 9, 10, 18, 19], [9, 10, 18, 19, 27], goal - X[-1]
            ):
                options = []
                for block in layers[lo:hi]:
                    ids = set(range(block["start"], block["start"] + block["size"]))
                    if change > 0:
                        options.extend(ids & (sel - sets[prefix]))
                    else:
                        options.extend(
                            sorted(ids - sel, key=lambda i: (priority[i], i))[:-1]
                        )
                options.sort(
                    key=when.get if change > 0 else priority.__getitem__,
                    reverse=change > 0,
                )
                part = set(options[: abs(change)])
                assert len(part) == abs(change)
                if change > 0:
                    sel -= part
                else:
                    sel |= part
            assert len(used - sel) == (m if prefix == minlast else lm)
            final = widths(sel, layers)
            assert (
                min(final) > 0
                and sets[prefix] <= sel
                and len(sel) == 536
                and np.array_equal(goal, aggregate(final))
            )
            assert np.all(abs(cuts(resource(final)) - cuts(target)) <= tol)
            witness.append(
                {
                    "arm": arm,
                    "prefix": prefix,
                    "restore": str(sorted(used - sel)),
                    "delete": str(sorted(sel - used)),
                    "widths": str(final),
                    "flops": resource(final)[0],
                    "params": resource(final)[1],
                }
            )
        for t in range(max(1, last - 4), min(100, last + 1) + 1):
            r = ps[t - 1]
            plans = r["sets"][: r["unique"]]
            allowed = []
            for j, plan in enumerate(plans):
                new = sets[t - 1] | set(plan["ids"])
                w = widths(new, layers)
                if w[-3:] == list(outputs) and np.any(
                    (possible <= aggregate(w)).all(axis=1)
                ):
                    allowed.append(j)
            choice = (
                min(allowed, key=lambda j: sum(plans[j]["search"]))
                if allowed and r["unique"] > 1
                else None
            )
            old = plans[r["map"][r["winner"]]]
            details.append(
                {
                    "arm": arm,
                    "t": t,
                    "unique": len(plans),
                    "viable": len(allowed),
                    "replacement": choice,
                    "search_delta": float(
                        np.mean(plans[choice]["search"]) - np.mean(old["search"])
                    )
                    if choice is not None
                    else None,
                    "diag_delta": float(
                        np.mean(plans[choice]["held"]) - np.mean(old["held"])
                    )
                    if choice is not None
                    else None,
                    "swaps": len(set(plans[choice]["ids"]) - set(old["ids"]))
                    if choice is not None
                    else None,
                    "winner_viable": int(r["map"][r["winner"]] in allowed),
                }
            )
for name, data in [
    ("trajectory", records),
    ("natural", summary),
    ("solutions", reach),
    ("examples", witness),
    ("boundary", details),
    ("stages", points),
]:
    save(name, data)
print("verified", len(records), len(reach), len(witness))
