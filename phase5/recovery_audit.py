"""Read existing phase 4/5 logs from output/AdaMCF_phase5. No training."""

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path("recovery")
out.mkdir(exist_ok=True)


def write(name, data):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        w.writeheader()
        w.writerows(data)


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]


def avg(v):
    v = list(v)
    return float(np.mean(v)) if v else None


def col(t, k):
    return np.array([r[k] for r in t], float)


def corr(x, y):
    return (
        np.corrcoef(x, y)[0, 1]
        if len(x) > 1 and np.std(x) > 1e-10 and np.std(y) > 1e-10
        else None
    )


seeds = range(101, 106)
arms = "CDEFGH"
hs = [1, 3, 5, 10]
ev = []
runs = []
mapping = {}
widths = []
byid = defaultdict(list)
pairs = []
sets = []
allwidth = []
timeline = []
for s, a in itertools.product(seeds, arms):
    d = Path("../AdaMCF_phase4/rms" if a in "CD" else "search") / str(s) / a
    hist = lines(d / "epochs.jsonl")
    logs = lines(d / "diagnostics/zo.jsonl")
    assert len(hist) == 205

    def index(name):
        return {r["period"] + 1: r for r in logs if r["event"] == name}

    cut = index("commit")
    search = index("search")
    groups = logs[0]["layers"]
    layout = {}
    for g in groups:
        sh = len(g["names"]) > 3
        stage = {16: 1, 32: 2, 64: 3}[g["size"]]
        name = (
            f"S{stage}_shared"
            if sh
            else "S%d_B%02d" % (stage, int(g["names"][0].split(".")[1]) + 1)
        )
        layout[name] = list(range(g["start"], g["start"] + g["size"]))
    assert not mapping or mapping == layout
    mapping = layout
    names = sorted(mapping)
    shared = {i for n in names if "shared" in n for i in mapping[n]}
    labels = {i: n for n in names for i in mapping[n]}
    assert len(labels) == 2128 and len(names) == 57
    val = np.array([r["validation"]["top1"] for r in hist[4:105]])
    ce = np.array([r["validation"]["loss"] for r in hist[4:105]])
    deleted = set()
    run = []
    tim = np.zeros(2128)
    for p in range(1, 101):
        ids = set(cut[p]["selected"])
        assert (
            cut[p]["match"]
            and len(ids) in (10, 11)
            and not ids & deleted
            and hist[p + 4]["period"] == p - 1
        )
        deleted.update(ids)
        tim[list(ids)] = p
        assert hist[p + 4]["selected"] == len(deleted)
        gain = probe = None
        if a in "EFGH":
            gain = 0.0
            if p in search:
                z = search[p]["held"]
                assert ids == set(z["actual"]["selected"])
                if z["actual"]["losses"]:
                    probe = np.mean(z["actual"]["losses"])
                    gain = np.mean(z["before"]["losses"]) - probe
        hit = sorted(shared & ids)
        r = dict(
            seed=s,
            arm=a,
            p=p,
            lr=hist[p + 4]["lr"],
            ids=" ".join(map(str, sorted(ids))),
            shared=" ".join(map(str, hit)),
            nshared=len(hit),
            pre=val[p - 1],
            post=val[p],
            drop=round(val[p - 1] - val[p], 6),
            ce=ce[p] - ce[p - 1],
            gain=gain,
            probe=probe,
        )
        for h in hs:
            if p + h > 100:
                continue
            rem = round(val[p - 1] - val[p + h], 6)
            r.update(
                {
                    f"rebound{h}": round(val[p + h] - val[p], 6),
                    f"remain{h}": rem,
                    f"ce_remain{h}": ce[p + h] - ce[p - 1],
                    f"back{h}": int(rem <= 0),
                    f"ever{h}": int(val[p + 1 : p + h + 1].max() >= val[p - 1]),
                }
            )
        run.append(r)
        for i in ids:
            byid[i].append(r)
    assert len(deleted) == 1064
    ev.extend(run)
    sets.append(deleted)
    timeline.append(tim)
    w = np.array([len(set(mapping[n]) - deleted) for n in names])
    allwidth.append(w)
    assert sum(w) == 1064 and min(w) > 0
    f = json.loads((d / "final.json").read_text(encoding="utf8"))
    u = dict(
        seed=s,
        arm=a,
        pruned=f["pruned"]["top1"],
        final=f["finetuned"]["top1"],
        final_ce=f["finetuned"]["loss"],
        macs=f["compact"]["conv_linear_macs"],
        params=f["compact"]["params"],
        net=sum(r["gain"] for r in run) if a in "EFGH" else None,
        drop_sum=sum(max(0, r["drop"]) for r in run),
        ce_sum=sum(max(0, r["ce"]) for r in run),
        end_val=val[-1],
        end_ce=ce[-1],
        shared_late=sum(r["nshared"] for r in run[-20:]),
    )
    for h in hs:
        t = [r for r in run[:-h] if r["drop"] > 0]
        u["back" + str(h)] = avg(r["back" + str(h)] for r in t)
        u["burden" + str(h)] = sum(max(0, r["remain" + str(h)]) for r in t)
    for j, n in enumerate(names):
        widths.append(
            dict(
                seed=s,
                arm=a,
                layer=n,
                start=mapping[n][0],
                orig=len(mapping[n]),
                width=w[j],
                ratio=w[j] / len(mapping[n]),
                removed=" ".join(map(str, sorted(set(mapping[n]) & deleted))),
            )
        )
        if "shared" in n:
            u[n] = w[j]
    for k in range(1, 4):
        v = w[[i for i, n in enumerate(names) if n.startswith(f"S{k}_B")]]
        for key, fn in [
            ("sum", np.sum),
            ("min", np.min),
            ("sd", np.std),
            ("first", lambda x: x[0]),
            ("last", lambda x: x[-1]),
            ("rough", lambda x: abs(np.diff(x)).mean()),
        ]:
            u[f"s{k}_{key}"] = fn(v)
        u[f"s{k}_late"] = sum(
            labels[i].startswith(f"S{k}_B") and tim[i] > 80 for i in deleted
        )
    u["thin"] = sum(
        w[j] / len(mapping[n]) <= 0.25 for j, n in enumerate(names) if "shared" not in n
    )
    runs.append(u)
for i, j in itertools.combinations(range(30), 2):
    x, y = runs[i], runs[j]
    common = sets[i] & sets[j]
    pairs.append(
        dict(
            left=str(x["seed"]) + x["arm"],
            right=str(y["seed"]) + y["arm"],
            scope="same_seed"
            if x["seed"] == y["seed"]
            else "same_arm"
            if x["arm"] == y["arm"]
            else "other",
            jaccard=len(common) / len(sets[i] | sets[j]),
            swap=1064 - len(common),
            time_gap=avg(abs(timeline[i][k] - timeline[j][k]) for k in common),
            width_l1=sum(abs(allwidth[i] - allwidth[j])),
            width_diff=sum(allwidth[i] != allwidth[j]),
            test_gap=abs(x["final"] - y["final"]),
            pruned_gap=abs(x["pruned"] - y["pruned"]),
        )
    )
write("pairs", pairs)
write("widths", widths)
write("runs", runs)
summary = []
for k, fn in (
    [
        ("all", lambda r: True),
        ("shared", lambda r: r["nshared"]),
        ("ordinary", lambda r: not r["nshared"]),
        ("large", lambda r: r["drop"] >= 1),
        ("small", lambda r: r["drop"] < 0.5),
        ("medium", lambda r: 0.5 <= r["drop"] < 1),
    ]
    + [(a, lambda r, a=a: r["arm"] == a) for a in arms]
    + [(str(p), lambda r, p=p: p <= r["p"] < p + 20) for p in range(1, 100, 20)]
):
    v = [r for r in ev if fn(r)]
    for h in hs:
        ok = [r for r in v if r["p"] <= 100 - h]
        t = [r for r in ok if r["drop"] > 0]
        q = [r for r in ok if r["ce"] > 0]
        summary.append(
            dict(
                scope=k,
                h=h,
                periods=len(v),
                positive=sum(r["drop"] > 0 for r in v),
                eligible=len(ok),
                n=len(t),
                drop=avg(col(t, "drop")),
                rebound=avg(col(t, f"rebound{h}")),
                remain=avg(col(t, f"remain{h}")),
                back=sum(r[f"back{h}"] for r in t),
                rate=avg(col(t, f"back{h}")),
                ever=avg(col(t, f"ever{h}")),
                ce_n=len(q),
                ce_rate=avg(r[f"ce_remain{h}"] <= 0 for r in q),
                all_remain=avg(col(ok, f"remain{h}")),
                drop_corr=corr(col(ok, "drop"), col(ok, f"remain{h}")),
            )
        )
write("summary", summary)


# Compare complete windows and compute phase-adjusted deviations within each seed.
keys = ["drop"] + [f"remain{h}" for h in hs]
for k in keys:
    for p in range(1, 101):
        t = [r for r in ev[p - 1 :: 100] if k in r]
        if not t:
            continue
        for s in seeds:
            ref = avg(r[k] for r in t if r["seed"] != s)
            for r in t:
                if r["seed"] == s:
                    r["adj_" + k] = r[k] - ref
write("periods", ev)


def group_stats(i, t):
    r = dict(
        id=i,
        layer=labels[i],
        n=len(t),
        seeds=len(set(v["seed"] for v in t)),
        arms=len(set(v["arm"] for v in t)),
    )
    if not t:
        return r
    r.update(
        earliest=min(col(t, "p")),
        latest=max(col(t, "p")),
        p=avg(col(t, "p")),
        sd=np.std(col(t, "p")),
        drop=avg(col(t, "drop")),
        positive=sum(v["drop"] > 0 for v in t),
        adj=avg(col(t, "adj_drop")),
    )
    for h in hs:
        q = [v for v in t if f"remain{h}" in v]
        b = [v for v in q if v["drop"] > 0]
        r.update(
            {
                f"n{h}": len(q),
                f"pos{h}": len(b),
                f"back{h}": avg(col(b, f"back{h}")),
                f"remain{h}": avg(col(q, f"remain{h}")),
                f"adj{h}": avg(col(q, f"adj_remain{h}")),
            }
        )
    return r


write("groups", [group_stats(i, byid[i]) for i in range(2128)])
write(
    "group_runs",
    [dict(id=i, layer=labels[i], **r) for i in range(2128) for r in byid[i]],
)
write(
    "shared_breakdown",
    [
        dict(
            scope=a,
            **group_stats(
                i, [r for r in byid[i] if str(r["seed"]) == a or r["arm"] == a]
            ),
        )
        for i in sorted(shared)
        if byid[i]
        for a in list(arms) + list(map(str, seeds))
    ],
)
# Within-ID early vs late and reproducibility across runs. Equal weight per ID.
match = []
for scope in ["same_seed", "same_arm"]:
    for typ in ["shared", "ordinary"]:
        for k in keys:
            results = []
            for i, t in byid.items():
                if (i in shared) != (typ == "shared"):
                    continue
                q = [r for r in t if k in r]
                z = []
                for x, y in itertools.combinations(q, 2):
                    if (
                        x["seed"] == y["seed"]
                        if scope == "same_seed"
                        else x["arm"] == y["arm"]
                    ):
                        if x["p"] > y["p"]:
                            x, y = y, x
                        z.append(
                            [
                                y["p"] - x["p"],
                                y[k] - x[k],
                                y["adj_" + k] - x["adj_" + k],
                                abs(y["adj_" + k] - x["adj_" + k]),
                            ]
                        )
                if not z:
                    continue
                z = np.array(z)
                w = z[z[:, 0] >= 5]
                results.append(
                    dict(
                        id=i,
                        scope=scope,
                        typ=typ,
                        k=k,
                        n=len(z),
                        gap=avg(z[:, 0]),
                        same=avg(z[:, 0] == 0),
                        abs_diff=avg(z[:, 3]),
                        far=len(w),
                        late_gap=avg(w[:, 1]),
                        late_adj=avg(w[:, 2]),
                    )
                )
            match.extend(results)
write("id_pairs", match)
# Retrospective out-of-seed prediction of relative performance. No training of networks.
metrics = []
predictions = []


def centered(v):
    return v - v.mean(1, keepdims=True)


def evaluate(scope, t, ykey, name, x):
    m = len(t) // 5
    y = centered(col(t, ykey).reshape(5, m))
    x = np.asarray(x, dtype=float).reshape(5, m, -1)
    x = centered(x)
    pred = np.zeros_like(y)
    for j in range(5):
        train = np.arange(5) != j
        a = x[train].reshape(4 * m, -1)
        b = y[train].ravel()
        if a.shape[1] == 1:
            den = (a * a).sum()
            if den > 1e-9:
                pred[j] = x[j, :, 0] * float(a[:, 0] @ b) / den
        else:
            gram = a @ a.T
            pred[j] = (
                x[j]
                @ a.T
                @ np.linalg.solve(
                    gram + np.eye(len(b)) * max(np.trace(gram) / len(b), 1e-9), b
                )
            )
    base = np.mean(y**2)
    err = (pred - y) ** 2
    folds = err.mean(1) < (y**2).mean(1)
    signs = [
        np.sign((y[j, i] - y[j, k]) * (pred[j, i] - pred[j, k]))
        for j in range(5)
        for i, k in itertools.combinations(range(m), 2)
        if y[j, i] != y[j, k]
    ]
    metrics.append(
        dict(
            scope=scope,
            target=ykey,
            feature=name,
            r=corr(x.ravel(), y.ravel()) if x.shape[-1] == 1 else None,
            cv_r=corr(pred.ravel(), y.ravel()),
            base_rmse=base**0.5,
            rmse=err.mean() ** 0.5,
            skill=1 - err.mean() / base,
            folds=sum(folds),
            pair_acc=avg((v + 1) / 2 for v in signs),
            **{
                f"sse_gain{s}": float((y[j] ** 2 - err[j]).sum())
                for j, s in enumerate(seeds)
            },
        )
    )
    for r, v, u in zip(t, y.ravel(), pred.ravel()):
        predictions.append(
            dict(
                scope=scope,
                seed=r["seed"],
                arm=r["arm"],
                target=ykey,
                feature=name,
                observed=v,
                predicted=u,
            )
        )


layers = []
for scope in ["EFGH", "CDEFGH"]:
    idx = [i for i, r in enumerate(runs) if r["arm"] in scope]
    t = [runs[i] for i in idx]
    features = {
        k: col(t, k)
        for k in t[0]
        if k not in ["seed", "arm", "pruned", "final", "final_ce"]
        and np.isfinite(col(t, k)).all()
        and np.ptp(col(t, k)) > 0
    }
    features["deleted_set"] = np.array(timeline)[idx] > 0
    features["width_profile"] = np.array(allwidth)[idx] / np.array(
        [len(mapping[n]) for n in names]
    )
    features["time_profile"] = np.where(
        np.array(timeline)[idx] > 0, 101 - np.array(timeline)[idx], 0
    )
    for ykey in ["final", "pruned", "final_ce"]:
        for name, x in features.items():
            evaluate(scope, t, ykey, name, x)
        for j, n in enumerate(names):
            x = np.array(allwidth)[idx, j]
            if np.ptp(x) == 0:
                continue
            evaluate(scope, t, ykey, n, x)
            layers.append(dict(**metrics.pop(), minimum=min(x), maximum=max(x)))
write("metrics", metrics)
write("layers", layers)
write("predictions", predictions)


# Actual first divergent decisions; no counterfactual extrapolation for later decisions.
branches = []
seen = set()
for s in seeds:
    paths = {}
    for a in "EFGH":
        log = lines(Path("search") / str(s) / a / "diagnostics/zo.jsonl")
        paths[a] = (
            {r["period"] + 1: r for r in log if r["event"] == "search"},
            [r for r in ev if r["seed"] == s and r["arm"] == a],
        )
    for a, b in itertools.combinations("EFGH", 2):
        la, xa = paths[a]
        lb, xb = paths[b]
        for x, y in zip(xa, xb):
            if x["ids"] == y["ids"]:
                continue
            p = x["p"]
            assert (
                x["pre"] == y["pre"] and la[p]["held_batches"] == lb[p]["held_batches"]
            )
            assert la[p]["held"]["before"] == lb[p]["held"]["before"]
            assert all(
                v["post"] == w["post"] and v["ce"] == w["ce"]
                for v, w in zip(xa[: p - 1], xb[: p - 1])
            )
            if x["probe"] > y["probe"]:
                x, y = y, x
            key = (s, p, x["ids"], y["ids"])
            if key in seen:
                break
            seen.add(key)
            ix = set(map(int, x["ids"].split()))
            iy = set(map(int, y["ids"].split()))
            branches.append(
                dict(
                    seed=s,
                    p=p,
                    lower=x["arm"],
                    higher=y["arm"],
                    gain=y["probe"] - x["probe"],
                    saved=" ".join(map(str, sorted(iy - ix))),
                    extra=" ".join(map(str, sorted(ix - iy))),
                    ce_gain=y["ce"] - x["ce"],
                    **{k: y[k] - x[k] for k in keys},
                )
            )
            break
write("branches", branches)
# Candidate proxies computed at decision time. References exclude the target seed.
cand = []
ref = {}
for s in seeds:
    ts = np.array(timeline)[[r["seed"] != s for r in runs]]
    ref[s] = [(np.where(ts > 0, ts, 101) <= p).mean(0) for p in range(101)]
for row, r in zip(
    csv.DictReader(open("periods.csv", encoding="utf-8-sig")), ev, strict=True
):
    assert (int(row["seed"]), row["arm"], int(row["p"])) == (
        r["seed"],
        r["arm"],
        r["p"],
    )
    p = r["p"]
    s = r["seed"]
    if p == 1:
        w = {n: len(mapping[n]) for n in names}
    actual = set(json.loads(row["selected"]))
    before = set(json.loads(row["before"]))
    assert actual == set(map(int, r["ids"].split()))

    def profile(ids):
        q = w.copy()
        for i in ids:
            q[labels[i]] -= 1
        return q

    def spread(q, k):
        return np.std([v for n, v in q.items() if n.startswith(f"S{k}_B")])

    q = profile(actual)
    if r["gain"] is not None and actual != before:
        b = profile(before)
        v = ref[s][p]
        cand.append(
            dict(
                **r,
                shared_saved=len(before & shared) - len(actual & shared),
                consensus=sum(v[list(actual)]) - sum(v[list(before)]),
                thin_cost=sum(1 / w[labels[i]] for i in before)
                - sum(1 / w[labels[i]] for i in actual),
                sd2=spread(q, 2) - spread(b, 2),
                b10=q["S3_B10"] - b["S3_B10"],
            )
        )
    w = q
assert len(cand) == 409
write("candidates", cand)
scores = []
for k in keys:
    for feature in ["gain", "shared_saved", "consensus", "thin_cost", "sd2", "b10"]:
        t = [r for r in cand if k in r]
        x = col(t, feature)
        y = -col(t, "adj_" + k)
        scores.append(
            dict(
                feature=feature,
                k=k,
                n=len(t),
                nonzero=sum(abs(x) > 1e-9),
                r=corr(x, y),
                **{
                    str(s): corr(x[col(t, "seed") == s], y[col(t, "seed") == s])
                    for s in seeds
                },
            )
        )
write("candidate_scores", scores)
# Select a layer using only four seeds per fold. Evaluate on the fifth.
nested = []
for scope in ["EFGH", "CDEFGH"]:
    ix = [i for i, r in enumerate(runs) if r["arm"] in scope]
    m = len(scope)
    x = centered(np.array(allwidth)[ix].reshape(5, m, -1))
    y = centered(col([runs[i] for i in ix], "final").reshape(5, m))
    for j, s in enumerate(seeds):
        a = x[np.arange(5) != j].reshape(-1, len(names))
        b = y[np.arange(5) != j].ravel()
        den = np.sum(a * a, axis=0)
        z = int(np.argmax(abs(a.T @ b) / np.sqrt(np.maximum(den, 1e-9))))
        pred = x[j, :, z] * (a[:, z] @ b) / den[z]
        nested.append(
            dict(
                scope=scope,
                seed=s,
                layer=names[z],
                base=sum(y[j] ** 2),
                error=sum((y[j] - pred) ** 2),
            )
        )
write("nested", nested)


# Reconstruct compact convolution + linear MACs, and history-only candidate proxies.
def macs(w):
    c = w["S1_shared"]
    v = 27 * c * 1024
    for j in range(1, 4):
        outc = w[f"S{j}_shared"]
        area = 1024 // 4 ** (j - 1)
        if j > 1:
            v += area * c * outc
        for k in range(1, 19):
            v += 9 * area * w[f"S{j}_B{k:02d}"] * (c + outc)
            c = outc
    return v + 100 * c


for u, w in zip(runs, allwidth):
    assert macs(dict(zip(names, w))) == u["macs"]


# Out-of-seed group history. Train residuals are centered only on training seeds.
def ids(r):
    return list(map(int, r["ids"].split()))


risk = []
for h in [0] + hs:
    k = "drop" if not h else f"remain{h}"
    for s in seeds:
        vals = np.array([r.get(k, np.nan) for r in ev]).reshape(5, 6, 100)[
            :, :, : 100 - h
        ]
        tr = np.arange(101, 106) != s
        mu = vals[tr].mean((0, 1))
        count = np.zeros(2128)
        total = np.zeros(2128)
        for r in ev:
            if r["seed"] == s or k not in r:
                continue
            block = ids(r)
            count[block] += 1
            total[block] += r[k] - mu[r["p"] - 1]
        prior = total / (count + 6)
        for r in ev:
            if r["seed"] != s or k not in r:
                continue
            x = prior[ids(r)]
            risk.append(
                dict(
                    seed=s,
                    arm=r["arm"],
                    p=r["p"],
                    h=h,
                    actual=r[k],
                    residual=r[k] - mu[r["p"] - 1],
                    mean_risk=x.mean(),
                    max_risk=x.max(),
                    shared=r["nshared"],
                )
            )
write("risk", risk)
# Prequential test of state signals: coefficients estimated on other seeds only.
state = []
for h in hs:
    for feature in [
        "drop",
        "ce",
        "nshared",
        "pre",
        "prior_drop",
        "prior_ce",
        "prior5",
        "prior5ce",
        "state",
        "lag_only",
    ]:
        residual = []
        predict = []
        better = 0
        for s in seeds:
            x = []
            y = []
            for i, r in enumerate(ev):
                p = r["p"]
                if p < 6 or p > 100 - h:
                    continue
                prev = ev[i - 5 : i]
                vals = dict(
                    drop=r["drop"],
                    ce=r["ce"],
                    nshared=r["nshared"],
                    pre=r["pre"],
                    prior_drop=prev[-1]["drop"],
                    prior_ce=prev[-1]["ce"],
                    prior5=sum(q["drop"] for q in prev),
                    prior5ce=sum(q["ce"] for q in prev),
                )
                vals["lag_only"] = [
                    vals[n]
                    for n in ["pre", "prior_drop", "prior_ce", "prior5", "prior5ce"]
                ]
                vals["state"] = vals["lag_only"] + [r["drop"], r["ce"]]
                x.append(vals[feature])
                y.append(r[f"remain{h}"])
            x = np.array(x, float).reshape(5, 6, 95 - h, -1)
            y = np.array(y).reshape(5, 6, 95 - h)
            tr = np.arange(101, 106) != s
            x -= x[tr].mean((0, 1))
            y -= y[tr].mean((0, 1))
            a = x[tr].reshape(-1, x.shape[-1])
            b = y[tr].ravel()
            pred = (x[s - 101] @ np.linalg.lstsq(a, b, rcond=None)[0]).ravel()
            obs = y[s - 101].ravel()
            residual.extend(obs)
            predict.extend(pred)
            better += int(sum((pred - obs) ** 2) < sum(obs**2))
        state.append(
            dict(
                feature=feature,
                h=h,
                n=len(residual),
                phase_rmse=np.mean(np.square(residual)) ** 0.5,
                rmse=np.mean(np.square(np.subtract(residual, predict))) ** 0.5,
                r=corr(residual, predict),
                skill=1
                - np.mean(np.square(np.subtract(residual, predict)))
                / np.mean(np.square(residual)),
                folds=better,
            )
        )
write("state", state)


# Effect of sharing the pre-period reference in the response and predictors.
absolute = []
for h in hs:
    y = col([r for r in ev if 6 <= r["p"] <= 100 - h], "pre") - col(
        [r for r in ev if 6 <= r["p"] <= 100 - h], f"remain{h}"
    )
    y = y.reshape(5, 6, -1)
    for feature in ["drop", "ce", "pre", "post"]:
        x = col([r for r in ev if 6 <= r["p"] <= 100 - h], feature).reshape(y.shape)
        err = []
        base = []
        better = 0
        for s in seeds:
            tr = np.arange(101, 106) != s
            a = x - x[tr].mean((0, 1))
            b = y - y[tr].mean((0, 1))
            beta = np.sum(a[tr] * b[tr]) / np.sum(a[tr] ** 2)
            v = b[s - 101]
            u = v - beta * a[s - 101]
            better += int(np.sum(u**2) < np.sum(v**2))
            err.extend(u.ravel())
            base.extend(v.ravel())
        absolute.append(
            dict(
                h=h,
                feature=feature,
                skill=1 - np.sum(np.square(err)) / np.sum(np.square(base)),
                folds=better,
            )
        )
write("absolute", absolute)
