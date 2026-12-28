"""Run from output/AdaMCF_phase5. Replay each decision on its own logged state."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np

out = Path("capacity")
out.mkdir(exist_ok=True)


def write(name, t):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=t[0].keys())
        w.writeheader()
        w.writerows(t)


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]


labels = ["L1", "RMS", "Cos", "Fisher", "GW", "mix"]


def moments(a):
    return [a.mean(), *np.percentile(a, [10, 50, 90])]


def ranks(x):
    # midranks, including ties
    _v, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - n / 2)[inv.ravel()] * 100 / len(x)


def distribution(name, which):
    rows = []
    for key in np.unique(which):
        mask = which == key
        for j, l in enumerate(labels):
            rows.append(
                {
                    "scope": key,
                    "score": l,
                    "n": mask.sum(),
                    "score_mean": V[j, mask].mean(),
                    "q10": np.percentile(V[j, mask], 10),
                    "median": np.median(V[j, mask]),
                    "q90": np.percentile(V[j, mask], 90),
                    "rank": R[j, mask].mean(),
                    "bottom10": (R[j, mask] < 10).mean(),
                    "picked": T[mask].sum(),
                    "ratio": T[mask].mean(),
                }
            )
    write(name, rows)


details = []
plans = []
tracks = []
raw = []
snap = []
switch = []
snap_keys = []
for s, a in itertools.product(range(101, 106), "CDEFGH"):
    d = Path("../AdaMCF_phase4/rms" if a in "CD" else "search") / str(s) / a
    logs = lines(d / "diagnostics/zo.jsonl")
    hist = lines(d / "epochs.jsonl")
    groups = logs[0]["layers"]
    assert logs[0]["divisible"] == 1
    size = np.array([g["size"] for g in groups])
    cuts = np.array([g["start"] for g in groups])
    loc = np.repeat(np.arange(57), size)
    shared = np.array([len(g["names"]) > 3 for g in groups])
    stage = np.array([{16: 1, 32: 2, 64: 3}[n] for n in size])
    st = stage[loc]
    ordinary = ~shared[loc]
    names = [
        f"S{k}_shared" if sh else f"S{k}_B{int(g['names'][0].split('.')[1]) + 1:02d}"
        for g, k, sh in zip(groups, stage, shared)
    ]
    if not snap_keys:
        snap_keys = names
    assert names == snap_keys
    start = [r for r in logs if r["event"] == "start"]
    commit = [r for r in logs if r["event"] == "commit"]
    used = set()
    widths = [size.copy()]
    for p, (z, c) in enumerate(zip(start, commit), 1):
        with np.load(d / f"diagnostics/scores/step_{z['step']:08d}.npz") as f:
            assert used == set(f["used"])
            X = np.stack([f[k] for k in z["keys"]])
        assert z["keys"] == [
            "l1_avg_magnitude",
            "rms_magnitude",
            "cosine_similarity",
            "fisher",
            "grad_weight_product",
        ]
        free = np.ones(2128, bool)
        free[list(used)] = False
        width = widths[-1]
        alpha = np.asarray(hist[p + 4]["alpha"], np.float32)
        alpha /= alpha.sum()
        fused = sum(v * w for v, w in zip(X, alpha))
        scores = np.vstack((X, fused))
        eligible = free & (width[loc] > 1)
        mask = eligible & ordinary
        ids = np.flatnonzero(mask)
        actual = set(c["selected"])
        quota = len(actual)
        picked = np.zeros(2128, bool)
        picked[list(actual)] = True
        assert c["match"] and eligible[picked].all()
        rank = np.stack([ranks(v[mask]) for v in scores])
        bucket = np.searchsorted([2, 4, 8, 16, 32, 64], width[loc[mask]])
        raw.append(
            (
                scores[:, mask],
                rank.astype("f4"),
                st[mask].astype("i1"),
                bucket.astype("i1"),
                picked[mask],
                loc[mask].astype("i1"),
                np.full(len(ids), (p - 1) // 20, dtype="i1"),
            )
        )
        base = {"seed": s, "arm": a, "p": p}
        selected = np.bincount(loc[picked], minlength=57)
        after = width - selected
        assert min(after) >= 1
        layer_mean = np.add.reduceat(scores * free, cuts, axis=1) / width
        for j, n in enumerate(names):
            sub = slice(cuts[j], cuts[j] + size[j])
            live = free[sub]
            details.append(
                dict(
                    **base,
                    layer=n,
                    before=width[j],
                    cut=selected[j],
                    after=after[j],
                    **{key: v for key, v in zip(labels, layer_mean[:, j])},
                )
            )
        for k in [1, 2, 3]:
            q = ordinary & (st == k)
            snap.append(
                dict(
                    **base,
                    stage=k,
                    width=after[(stage == k) & ~shared].sum(),
                    one=sum((stage == k) & ~shared & (after == 1)),
                    eligible=np.sum(eligible & q),
                    removed=np.sum(picked & q),
                    rejected=np.sum(
                        (width[loc] == 1) & q & free & (fused <= max(fused[picked]))
                    ),
                    **{
                        key: v
                        for key, v in zip(labels, scores[:, q & eligible].mean(1))
                    },
                )
            )

        def pick(v, width=width, eligible=eligible, loc=loc, quota=quota):
            cap = width.copy() - 1
            result = set()
            for i in np.argsort(np.where(eligible, v, np.inf), kind="stable"):
                j = loc[i]
                if cap[j] > 0:
                    result.add(int(i))
                    cap[j] -= 1
                    if len(result) == quota:
                        return result
            raise ValueError()

        equal = sum(X * 0.2)
        rules = dict(
            actual=fused,
            equal=equal,
            **dict(zip(labels, X)),
            **{"no_" + k: sum(X) - v for k, v in zip(labels, X)},
        )
        for key, v in rules.items():
            plan = pick(v)
            if key == "actual":
                assert plan == actual, (s, a, p, plan, actual)
            plan_idx = np.array(list(plan))
            hit = np.bincount(loc[plan_idx], minlength=57)
            plans.append(
                dict(
                    **base,
                    rule=key,
                    swap=len(plan - actual),
                    s1=sum(hit[(stage == 1) & ~shared]),
                    s2=sum(hit[(stage == 2) & ~shared]),
                    s3=sum(hit[(stage == 3) & ~shared]),
                    shared=sum(hit[shared]),
                    one=sum((stage == 1) & ~shared & (width > 1) & (width - hit == 1)),
                    ids=" ".join(map(str, sorted(plan))),
                )
            )
        for j in np.where((stage == 1) & ~shared & (after == 1) & (width > 1))[0]:
            remaining = np.flatnonzero(free & (loc == j) & ~picked)
            last = np.flatnonzero(picked & (loc == j))
            loser = last[np.argmax(fused[last])]
            winner = remaining[0]
            switch.append(
                dict(
                    **base,
                    layer=names[j],
                    width=width[j],
                    deleted=loser,
                    survivor=winner,
                    **{k: float(u[loser]) for k, u in zip(labels, scores)},
                    **{"kept_" + k: float(u[winner]) for k, u in zip(labels, scores)},
                )
            )
        used.update(actual)
        widths.append(after)
    assert len(used) == 1064 and len(widths) == 101
    for j, n in enumerate(names):
        t = np.array(widths)[:, j]
        tracks.append(
            dict(
                seed=s,
                arm=a,
                layer=n,
                first=int(np.argmax(t < t[0])) if min(t) < t[0] else None,
                **{
                    f"to{k}": int(np.argmax(t <= k)) if min(t) <= k else None
                    for k in [8, 4, 2, 1]
                },
                **{f"w{p}": t[p] for p in range(0, 101, 10)},
            )
        )
for name, t in [
    ("trajectory", tracks),
    ("stage", snap),
    ("layer_period", details),
    ("plans", plans),
    ("last_cut", switch),
]:
    write(name, t)
V, R, S, B, T, L, P = [np.concatenate(v, axis=-1) for v in zip(*raw)]
del raw, details
for name, k in [
    ("scores_stage", S),
    ("scores_width", 10 * S + B),
    ("scores_time", 10 * S + P),
    ("scores_layer", L),
]:
    distribution(name, k)
write("layer_key", [{"idx": j, "layer": n} for j, n in enumerate(names)])
print("validated", len(snap) // 3, len(switch), len(T))
