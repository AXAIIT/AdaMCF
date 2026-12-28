"""Join checkpoint activations with the next decision and subsequent 10-period cuts."""

import csv
import functools
import itertools
import json
import operator
from pathlib import Path

import numpy as np

out = Path("capacity")


def read(n):
    with (out / (n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def merge(n):
    return functools.reduce(
        operator.iadd, [read(n + "_" + str(i)) for i in range(4)], []
    )


def write(n, t):
    with (out / (n + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=t[0].keys())
        w.writeheader()
        w.writerows(t)


def ranks(x):
    _, i, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - c / 2)[i.ravel()] * 100 / len(x)


def key(r):
    return (int(r["seed"]), r["arm"], int(r["t"]))


def group(t, k):
    return {v: [r for r in t if r[k] == v] for v in sorted({r[k] for r in t})}


def avg(t, k):
    return np.mean([float(r[k]) for r in t])


probes = merge("probe")
act = merge("activity")
assert len(act) == 56 * 55 and len(probes) == 3030
acts = []
for (t, b), items in itertools.groupby(
    sorted(
        [r for r in act if r["stage"] == "1" and r["feature_drop"]],
        key=lambda r: (int(r["t"]), r["block"]),
    ),
    key=lambda r: (int(r["t"]), r["block"]),
):
    v = list(items)
    acts.append(
        dict(
            t=t,
            block=b,
            n=len(v),
            **{
                k: avg(v, k)
                for k in v[0]
                if k not in ["seed", "arm", "t", "stage", "block"]
            },
        )
    )
write("feature_summary", acts)
actual = {key(r): r for r in probes if r["rule"] == "actual"}
comparison = []
for r in probes:
    if r["rule"] not in ["width", "floor2", "floor4", "equal", "stage"]:
        continue
    ref = actual[key(r)]
    comparison.append(
        dict(
            **r,
            changed=int(r["selected"] != ref["selected"]),
            extra_s1=int(r["s1"]) - int(ref["s1"]),
            extra_loss=float(r["loss"]) - float(ref["loss"]),
            extra_drop=float(r["drop"]) - float(ref["drop"]),
        )
    )
write("paired", comparison)
activation = {}
for i in range(4):
    for r in read("channels_" + str(i)):
        k = key(r)
        if k not in activation:
            activation[k] = np.full(2128, -1.0)
        activation[k][int(r["id"])] = float(r["activation"])
        assert (float(r["activation"]) > 0) == bool(int(r["nonzero"]))
assert len(activation) == 301 and all(sum(x >= 0) == 2016 for x in activation.values())
pre = activation[101, "C", -1]
names = ["L1", "RMS", "Cos", "Fisher", "GW", "mix"]
table = []
cross = []
cells = []
alpha_rows = []
size_rows = []
swaps = merge("swap")
corrections = []
for s, a in itertools.product(range(101, 106), "CDEFGH"):
    d = Path("../AdaMCF_phase4/rms" if a in "CD" else "search") / str(s) / a
    logs = [
        json.loads(v)
        for v in (d / "diagnostics/zo.jsonl").read_text(encoding="utf8").splitlines()
    ]
    hist = [
        json.loads(v)
        for v in (d / "epochs.jsonl").read_text(encoding="utf8").splitlines()
    ]
    starts = [r for r in logs if r["event"] == "start"]
    commits = [r for r in logs if r["event"] == "commit"]
    groups = logs[0]["layers"]
    elements = np.ones(2128)
    for g in groups:
        if len(g["names"]) == 3:
            n = g["size"]
            name = next(k for k in g["names"] if k.endswith("conv1.weight"))
            inputs = n // 2 if n > 16 and ".0.conv1." in name else n
            elements[g["start"] : g["start"] + n] = 9 * inputs + 2
    st = np.repeat(
        [
            0 if len(g["names"]) > 3 else {16: 1, 32: 2, 64: 3}[g["size"]]
            for g in groups
        ],
        [g["size"] for g in groups],
    )
    loc = np.repeat(np.arange(len(groups)), [g["size"] for g in groups])
    cuts = np.array([g["start"] for g in groups])
    deleted = np.full(2128, 101)
    for p, r in enumerate(commits, 1):
        deleted[r["selected"]] = p
    for k in [1, 2, 3]:
        for active in [0, 1]:
            m = (st == k) & ((pre > 0) == active)
            cross.append(
                dict(
                    seed=s,
                    arm=a,
                    stage=k,
                    pre_active=active,
                    n=m.sum(),
                    **{
                        f"d{p}": np.sum(m & (deleted <= p))
                        for p in [10, 20, 30, 39, 40, 60, 80, 100]
                    },
                )
            )
    for p in range(1, 101):
        alpha_rows.append(
            dict(seed=s, arm=a, p=p, **dict(zip(names, hist[p + 4]["alpha"])))
        )
    for t in range(0, 100, 10):
        z = starts[t]
        assert set(map(int, actual[s, a, t]["selected"].split())) == set(
            commits[t]["selected"]
        )
        with np.load(d / f"diagnostics/scores/step_{z['step']:08d}.npz") as f:
            X = np.stack([f[k] for k in z["keys"]])
        alpha = np.array(hist[t + 5]["alpha"], np.float32)
        alpha /= sum(alpha)
        V = np.vstack([X, sum(v * w for v, w in zip(X, alpha))])
        free = deleted > t
        w = np.add.reduceat(free.astype(int), cuts)[loc]
        eligible = free & (st > 0) & (w > 1)
        act = activation[s, a, t]
        if t >= 40:
            m = eligible & (st >= 2) & (act > 0)
            for r in swaps:
                if key(r) != (s, a, t):
                    continue
                keep, cut = int(r["keep"]), int(r["cut"])
                # Both alternatives retain exactly the same shared widths.
                after = deleted > t + 1
                outputs = [
                    int(after[i : i + n].sum())
                    for i, n in [(448, 16), (784, 32), (1424, 64)]
                ]

                def cost(
                    i, st=st, elements=elements, groups=groups, loc=loc, outputs=outputs
                ):
                    stage = st[i] - 1
                    first = elements[i] == 9 * groups[loc[i]]["size"] // 2 + 2
                    oc = outputs[stage]
                    ic = outputs[stage - 1] if first else oc
                    return 9 * (ic + oc) * (1024 // 4**stage), 9 * (ic + oc) + 2

                r["extra_macs"] = cost(keep)[0] - cost(cut)[0]
                r["extra_params"] = cost(keep)[1] - cost(cut)[1]
                for power in [0, 0.25, 0.5, 1]:
                    U = X.astype(float)
                    for j in [3, 4]:
                        # Preserve the original total scale of ordinary groups.
                        z = st > 0
                        before = np.linalg.norm(U[j, z])
                        U[j, z] /= elements[z] ** power
                        U[j, z] *= before / np.linalg.norm(U[j, z])
                    contrib = (U[:, cut] - U[:, keep]) * alpha
                    if power == 0:
                        assert abs(contrib.sum() - float(r["gap"])) < 1e-7
                    corrections.append(
                        dict(
                            seed=s,
                            arm=a,
                            t=t,
                            protect=r["protect"],
                            keep=keep,
                            cut=cut,
                            power=power,
                            flip=int(contrib.sum() < 0 and power > 0),
                            extra_loss=r["extra_loss"],
                            extra_drop=r["extra_drop"],
                            **dict(zip(names, contrib)),
                        )
                    )
            for mode in ["sum", "per_element"]:
                U = X[:, m].astype(float)
                if mode == "per_element":
                    U[3:] /= elements[m]
                pct = np.stack([ranks(v) for v in U])
                for j in [2, 3]:
                    q = st[m] == j
                    size_rows.append(
                        dict(
                            seed=s,
                            arm=a,
                            t=t,
                            stage=j,
                            mode=mode,
                            n=q.sum(),
                            **dict(zip(names[:5], pct[:, q].mean(1))),
                        )
                    )
        assert np.all(act[(~free) & (st > 0)] == 0)
        for kind, mask in [
            ("all", eligible),
            ("live", eligible & (act > 0)),
            ("silent", eligible & (act == 0)),
        ]:
            if not mask.any():
                continue
            rank = np.array([ranks(v[mask]) for v in V])
            for k in [1, 2, 3]:
                part = st[mask] == k
                if not part.any():
                    continue
                sub = mask & (st == k)
                table.append(
                    dict(
                        seed=s,
                        arm=a,
                        t=t,
                        kind=kind,
                        stage=k,
                        n=sub.sum(),
                        next=np.sum(sub & (deleted == t + 1)),
                        next10=np.sum(sub & (deleted <= t + 10)),
                        **dict(zip(names, rank[:, part].mean(1))),
                        **dict(
                            zip(["median_" + n for n in names], np.median(V[:, sub], 1))
                        ),
                    )
                )
        if t == 0:
            for i in np.flatnonzero(st == 1):
                cells.append(
                    dict(
                        seed=s,
                        arm=a,
                        id=i,
                        block=1 + (i - 464) // 16,
                        pre=pre[i],
                        warm=act[i],
                        deleted=deleted[i] if deleted[i] <= 100 else None,
                        **dict(zip(names, V[:, i])),
                    )
                )
write("conditioned", table)
write("pre_cuts", cross)
write("S1_channels", cells)
write("weights", alpha_rows)
checks = []
for (k, t, stage), it in itertools.groupby(
    sorted(table, key=lambda r: (r["kind"], r["t"], r["stage"])),
    key=lambda r: (r["kind"], r["t"], r["stage"]),
):
    v = list(it)
    checks.append(
        dict(
            kind=k,
            t=t,
            stage=stage,
            n=sum(r["n"] for r in v),
            next=sum(r["next"] for r in v),
            next10=sum(r["next10"] for r in v),
            **{
                name: np.average([r[name] for r in v], weights=[r["n"] for r in v])
                for name in names
            },
        )
    )
write("conditioned_mean", checks)
write("size_control", size_rows)
write("corrections", corrections)
for r in swaps:
    old = actual[key(r)]
    assert abs(float(r["base_loss"]) - float(old["loss"])) < 1e-5
    assert int(r["keep"]) in list(map(int, old["selected"].split()))
    assert int(r["cut"]) not in list(map(int, old["selected"].split()))
write("swaps", swaps)
