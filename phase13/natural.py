"""Unconstrained calibration only. Run from a worktree next to the original experiment mirrors."""

import csv
import json
from pathlib import Path

import numpy as np
from cost56 import profile

out = Path("../natural56_calibration")
out.mkdir(exist_ok=True)
arms = ["A", "B", "C", "S", "G21"]
root = Path("../phase11_seed42/full/56")


def read(d, k):
    return json.loads((d / (k + ".json")).read_bytes())


def save(k, rows):
    with (out / (k + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measured(a):
    return read(
        Path(
            "../phase12_seed42/full/FT21"
            if a == "G21"
            else "../phase13_seed42/refit/full/FT" + a
        ),
        "thop",
    )


def asvector(p):
    return np.array([p["flops"], p["params"]])


dense = asvector(measured("G21")["dense"])


def cut(v):
    return 100 * (1 - v / dense)


target = cut(asvector(measured("G21")["compact"]))
N = 1072
layers = read(root / "A", "meta")["layers"]
members = np.array(
    [[int(g["start"] <= j < g["start"] + g["size"]) for j in range(N)] for g in layers]
)


def count(width):
    return asvector(profile([int(x) for x in width]))


assert np.array_equal(count(members.sum(axis=1)), dense)


def rank(s, used):
    free = ~used.copy()
    for g in layers:
        a = g["start"]
        ix = a + np.flatnonzero(free[a : a + g["size"]])
        if len(ix):
            free[ix[::-1][s[ix[::-1]].argmax()]] = False
    idx = np.argsort(s, kind="stable")
    return idx[free[idx]]


def ordered_curve(order):
    widths = members.sum(axis=1) - members[:, order].cumsum(axis=1).T
    assert widths.min() >= 1
    return np.vstack([np.zeros(2), cut(np.array([count(w) for w in widths]))])


def quota(n):
    return np.diff((2 * np.arange(101) * n + 100) // 200)


def replay(n, sc):
    # Hold each historical winner and score matrix fixed; no resource constraints.
    used = np.zeros(N, bool)
    for score_now, q in zip(sc, quota(n)):
        chosen = rank(score_now, used)[:q]
        used[chosen] = True
    assert used.sum() == n
    return cut(count(members @ (~used).astype(int))), int(used[1008:].sum())


def row(a, n, v):
    return {
        "arm": a,
        "groups": int(n),
        "group_pct": n * 100 / N,
        "Fcut": v[0],
        "Pcut": v[1],
        "Fgap": v[0] - target[0],
        "Pgap": v[1] - target[1],
    }


allcurves = []
actual = []
pred = []
test = []
plans = []
audit = []
summary = []
robust = []
replays = []
for a in arms:
    d = root / a
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    assert len(ps) == 100 and read(d, "meta")["seed"] == 42
    used = np.zeros(N, bool)
    order = []
    sc = []
    ends = []
    for i, r in enumerate(ps):
        with np.load(d / f"scores/{i:03d}.npz") as z:
            assert np.array_equal(np.sort(z["used"]), np.flatnonzero(used))
            s = np.array(r["alpha"], np.float32) @ z["z"]
        sc.append(s)
        indices = rank(s, used)[: r["quota"]]
        assert (
            sorted(indices) == r["chosen"]
            and len(indices) == quota(536)[i]
            and r["verified"]
        )
        order.extend(indices)
        used[indices] = True
        assert (members @ (~used).astype(int)).tolist() == r["widths"]
        ends.append(len(order))
    assert sorted(order) == read(d, "pruned")["selected"]
    history = ordered_curve(order)
    assert np.array_equal(count(ps[-1]["widths"]), asvector(measured(a)["compact"]))
    assert np.allclose(history[-1], replay(536, sc)[0])
    for i, n in enumerate(ends):
        actual.append(dict(period=i + 1, **row(a, n, history[n])))

    # Extrapolations re-evaluate no images. Curve beyond the archive is an estimate.
    def estimate(t, order=order, sc=sc, ends=ends, history=history):
        n = ends[t - 1]
        seen = np.zeros(N, bool)
        seen[order[:n]] = True
        steps = np.arange(121)

        def slope(w):
            start = ends[t - w - 1] if t > w else 0
            return history[n] + steps[:, None] * (history[n] - history[start]) / (
                n - start
            )

        def frozen(snapshot):
            ids = rank(snapshot, seen)[:120]
            w = members @ (~seen).astype(int) - members[:, ids].cumsum(axis=1).T
            return np.vstack([history[n], cut(np.array([count(x) for x in w]))])

        v = {
            "ratio": slope(t),
            "local10": slope(10),
            "local20": slope(20),
            "local40": slope(40),
            "last": frozen(sc[t - 1]),
            "mean10": frozen(np.mean(sc[t - 10 : t], axis=0)),
        }
        v["median"] = np.median(np.stack(list(v.values())), axis=0)
        return v

    # Rolling backtests restricted to past data; compare predicted cuts at a fixed horizon.
    for t in range(45, 96, 2):
        n = ends[t - 1]
        for model, curve in estimate(t).items():
            for h in [20, 40, 60, 80, 100]:
                if n + h <= 536:
                    err = curve[h] - history[n + h]
                    test.append(
                        {
                            "arm": a,
                            "period": t,
                            "h": h,
                            "model": model,
                            "errF": err[0],
                            "errP": err[1],
                        }
                    )
    forecasts = estimate(100)
    curve = np.vstack([history, forecasts["median"][1:]])
    for n, v in enumerate(curve):
        kind = (
            "endpoint" if n in ends else "rank_prefix" if n <= 536 else "extrapolation"
        )
        allcurves.append(dict(**row(a, n, v), source=kind))
    for j, key in enumerate(["F", "P"]):
        for model, ext in forecasts.items():
            c = np.vstack([history, ext[1:]])
            k = int(abs(c[:, j] - target[j]).argmin())
            pred.append(
                dict(
                    metric=key,
                    model=model,
                    **row(a, k, c[k]),
                    at_limit=int(k == len(c) - 1),
                )
            )
        near = min(ends, key=lambda i: abs(history[i, j] - target[j]))
        audit.append(
            dict(metric=key, period=ends.index(near) + 1, **row(a, near, history[near]))
        )
    for j, key in enumerate(["F", "P", "both"]):
        err = abs(curve - target)
        k = int((err[:, j] if j < 2 else err.max(axis=1)).argmin())
        plans.append(dict(metric=key, **row(a, k, curve[k])))

    for j, metric in enumerate(["F", "P"]):
        n = plans[-3 + j]["groups"]
        matched = np.flatnonzero(abs(curve[:, j] - target[j]) <= 0.5)
        modelset = [
            x["groups"]
            for x in pred
            if x["arm"] == a and x["metric"] == metric and x["model"] != "median"
        ]
        steps = abs(n - 536)
        errs = []
        if steps:
            for t in range(45, 100, 2):
                before = ends[t - 1]
                if before + steps <= 536:
                    errs.append(
                        float(
                            estimate(t)["median"][steps, j] - history[before + steps, j]
                        )
                    )
        trials = sorted({536, *range(n - 15, n + 16)}) if a != "G21" else [536]
        pairs = []
        for trial in trials:
            val, shared = replay(trial, sc)
            vals = [float(curve[trial, j] - target[j]), float(val[j] - target[j])]
            pairs.append((max(map(abs, vals)), abs(trial - n), trial, val, shared))
            replays.append(
                dict(
                    metric=metric,
                    shared=shared,
                    **row(a, trial, val),
                    pathF=curve[trial, 0],
                    pathP=curve[trial, 1],
                    worst=pairs[-1][0],
                )
            )
        worst, _, k, value, shared = min(pairs, key=lambda r: r[:3])
        valid = [t[2] for t in pairs if t[0] <= 0.5]
        robust.append(
            dict(
                metric=metric,
                **row(a, k, curve[k]),
                replayF=value[0],
                replayP=value[1],
                shared=shared,
                worst=worst,
                both_under_half=str(valid),
                quotas=str(
                    dict(
                        zip(
                            *[
                                v.tolist()
                                for v in np.unique(quota(k), return_counts=True)
                            ]
                        )
                    )
                ),
            )
        )
        val, shared = replay(n, sc)
        summary.append(
            dict(
                metric=metric,
                **row(a, n, curve[n]),
                provenance="endpoint"
                if n in ends
                else "within"
                if n < 536
                else "forecast",
                matched_min=matched.min(),
                matched_max=matched.max(),
                model_min=min(modelset),
                model_max=max(modelset),
                replayF=val[0],
                replayP=val[1],
                shared=shared,
                horizon=steps,
                n_tests=len(errs),
                mae=np.mean(np.abs(errs)) if errs else None,
                p90=np.percentile(np.abs(errs), 90) if errs else None,
                quotas=str(
                    dict(
                        zip(
                            *[
                                v.tolist()
                                for v in np.unique(quota(n), return_counts=True)
                            ]
                        )
                    )
                ),
            )
        )
        assert int(np.floor(round(n / N * 100, 2) * N / 100 + 0.5)) == n
save("recommended", summary)
save("pilot", robust)
save("schedule_replay", replays)
save("trajectory", actual)
save("prefix", allcurves)
save("models", pred)
save("backtest", test)
save("initial", plans)
save("observed", audit)
