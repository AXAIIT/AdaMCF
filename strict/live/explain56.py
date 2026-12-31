"""Offline matched comparison of uniform and grid fusion, both protocols."""

import csv
import json
import math
from statistics import mean, median

import numpy as np
from budget56 import ROOT
from guard import authorize

authorize()
live = ROOT.parent / "live56_results"
out = live / "AG"


def read(d, key):
    return json.loads((d / (key + ".json")).read_bytes())


def rows(d, key):
    return list(map(json.loads, (d / (key + ".jsonl")).read_bytes().splitlines()))


def save(k, data):
    with (out / (k + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def stats(v):
    return {
        "n": len(v),
        "avg": mean(v),
        "median": median(v),
        "win": sum(t < -1e-6 for t in v),
        "tie": sum(abs(t) <= 1e-6 for t in v),
        "lose": sum(t > 1e-6 for t in v),
    }


names = ["A", "G21", "A0", "G0"]
ps = {}
val = {}
deleted = {}
dates = {}
logs = []
for name in names:
    d = (
        (ROOT.parent / "phase11_seed42/full/56" / ("A" if name == "A0" else "G21"))
        if name.endswith("0")
        else live / "full" / name
    )
    with np.load(d / "ids.npz") as ids, np.load(live / "full/A/ids.npz") as ref:
        assert all(np.array_equal(ids[k], ref[k]) for k in ref.files)
    meta = read(d, "meta")
    layers = meta["layers"]
    ps[name] = rows(d, "periods")
    val[name] = [r["val"] for r in rows(d, "epochs")[4:105]]
    assert len(ps[name]) == 100 and len(val[name]) == 101
    dates[name] = {}
    deleted[name] = [set()]
    for t, r in enumerate(ps[name], 1):
        z = set(r["chosen"])
        assert not z & deleted[name][-1] and r["period"] == t
        deleted[name].append(deleted[name][-1] | z)
        dates[name].update(dict.fromkeys(z, t))
        logs.append(
            {
                "arm": name,
                "t": t,
                "pre": val[name][t - 1]["top1"],
                "post": val[name][t]["top1"],
                "post_ce": val[name][t]["loss"],
                "damage": mean(r["sets"][r["map"][r["winner"]]]["held"])
                - mean(r["base"]),
            }
        )
    assert (
        sorted(dates[name]) == read(d, "pruned")["selected"] and max(dates[name]) < 1008
    )
    if name == "G21":
        weights = meta["weights"]
save("validation", logs)


def layer_id(gid):
    return next(
        i
        for i, g in enumerate(layers[:27])
        if g["start"] <= gid < g["start"] + g["size"]
    )


def where(j):
    return f"layer{j // 9 + 1}.{j % 9}.conv1"


def final_width(a):
    return np.array(ps[a][-1]["widths"][:27])


trajectory = []
for a, g in [
    ("A", "G21"),
    ("A0", "G0"),
    ("A", "G0"),
    ("A0", "G21"),
    ("A", "A0"),
    ("G21", "G0"),
]:
    for t in range(1, 101):
        aa = deleted[a][t]
        gg = deleted[g][t]
        wa = np.array(ps[a][t - 1]["widths"][:27])
        wg = np.array(ps[g][t - 1]["widths"][:27])
        common = aa & gg
        assert np.array_equal(
            wa,
            [
                l["size"]
                - len(aa.intersection(range(l["start"], l["start"] + l["size"])))
                for l in layers[:27]
            ],
        )
        distance = int(abs(wa - wg).sum() / 2)
        trajectory.append(
            {
                "left": a,
                "right": g,
                "t": t,
                "n": len(aa),
                "shared": len(common),
                "overlap": len(common) / len(aa),
                "jaccard": len(common) / len(aa | gg),
                "different": len(aa - gg),
                "width_distance": distance,
                "within_layer": len(aa - gg) - distance,
                "equal_blocks": sum(wa == wg),
                "MAE": abs(wa - wg).mean(),
                "same_now": len(
                    set(ps[a][t - 1]["chosen"]) & set(ps[g][t - 1]["chosen"])
                ),
                "top1_right_left": val[g][t]["top1"] - val[a][t]["top1"],
                "CE_right_left": val[g][t]["loss"] - val[a][t]["loss"],
            }
        )
save("trajectory", trajectory)
groups = []
blocks = []
for j, l in enumerate(layers[:27]):
    ids = set(range(l["start"], l["start"] + l["size"]))
    a = ids & deleted["A"][-1]
    g = ids & deleted["G21"][-1]
    blocks.append(
        dict(
            block=where(j),
            size=l["size"],
            **{k: final_width(k)[j] for k in names},
            gap=len(a) - len(g),
            both=len(a & g),
            only_A=len(a - g),
            only_G21=len(g - a),
            avg_delay=mean([dates["G21"][i] - dates["A"][i] for i in a & g])
            if a & g
            else None,
        )
    )
    for i in sorted(ids):
        common = i in a & g
        groups.append(
            dict(
                gid=i,
                block=where(j),
                local=i - l["start"],
                **{k: dates[k].get(i) for k in names},
                G_minus_A=dates["G21"][i] - dates["A"][i] if common else None,
            )
        )
save("groups", groups)
save("blocks", blocks)
effects = []
for a in ["A", "G21"]:
    nat = "A0" if a == "A" else "G0"
    for t, (r, n) in enumerate(zip(ps[a], ps[nat]), 1):
        raw = set(r["sets"][r["raw_map"][r["native"]]]["ids"])
        pick = set(r["chosen"])
        for gid in sorted(raw ^ pick):
            effects.append(
                {
                    "arm": a,
                    "t": t,
                    "gid": gid,
                    "layer": where(layer_id(gid)),
                    "decision": "spared" if gid in raw else "added",
                    "strict_t": dates[a].get(gid),
                    "natural_t": dates[nat].get(gid),
                    "in_other": int(gid in deleted["A" if a == "G21" else "G21"][-1]),
                    "delta_ce": r["delta_ce"],
                }
            )
save("interventions", effects)
decisions = []
defer = []
for t, r in enumerate(ps["G21"], 1):
    choices = [r["sets"][j] for j in r["map"]]
    fixed = {k: r["sets"][v] for k, v in r["references"].items()}
    sel = choices[r["winner"]]
    singles = [x for w, x in zip(weights, choices) if max(w) == 1]
    fixed["S"] = min(singles, key=lambda x: sum(x["search"]))
    prior = choices[ps["G21"][t - 2]["winner"]] if t > 1 else None
    references = [fixed[k] for k in "ABC"] + singles
    now = mean(sel["held"])

    def gap(x, now=now):
        return now - mean(x["held"])

    new = set(sel["ids"]) - set(fixed["A"]["ids"])
    kept = set(fixed["A"]["ids"]) - set(sel["ids"])
    for i in kept:
        defer.append(
            {
                "t": t,
                "gid": i,
                "block": where(layer_id(i)),
                "G_delete": dates["G21"].get(i),
                "delay": dates["G21"][i] - t if i in dates["G21"] else None,
                "actual_A": dates["A"].get(i),
                "gap": gap(fixed["A"]),
            }
        )
    diff = np.array(sel["held"]) - fixed["A"]["held"]
    v = {
        "t": t,
        "weight": str(r["alpha"]),
        "unique": r["unique"],
        "A_gap": gap(fixed["A"]),
        "C_gap": gap(fixed["C"]),
        "S_gap": gap(fixed["S"]),
        "best_simple": max(map(gap, references)),
        "prev": gap(prior) if prior else None,
        "novel": int(all(sel["ids"] != x["ids"] for x in references)),
        "single_unreachable": int(all(sel["ids"] != x["ids"] for x in singles)),
        "batch_win": sum(diff < -1e-6),
        "added": str(sorted(new)),
        "spared": str(sorted(kept)),
        "persist": sum(i not in dates["G21"] for i in kept),
        "late": int(t >= 92),
        "guard": r["changed_groups"],
        "native_gain": now - mean(r["sets"][r["map"][r["native"]]]["held"]),
    }
    v["all_beat"] = int(v["best_simple"] < -1e-6)
    v["adaptive"] = int(v["all_beat"] and prior is not None and v["prev"] < -1e-6)
    v["robust"] = int(v["adaptive"] and v["batch_win"] >= 3)
    for h in (0, 1, 3, 5, 10):
        k = t + h
        for field in ["top1", "loss"]:
            delta = (
                [val[a][k][field] - val[a][t - 1][field] for a in ["G21", "A"]]
                if k <= 100
                else None
            )
            v[f"{field}_diff_{h}"] = delta[0] - delta[1] if delta else None
            v[f"{field}_gap_{h}"] = (
                val["G21"][k][field] - val["A"][k][field] if delta else None
            )
        v[f"same_diag_{h}"] = (
            mean(ps["G21"][k - 1]["base"]) - mean(ps["A"][k - 1]["base"])
            if k <= 100 and h in [5, 10]
            else None
        )
    decisions.append(v)
save("decisions", decisions)
save("deferred", defer)
recovery = []
for tag, func in [
    ("all", lambda r: True),
    ("winA", lambda r: r["A_gap"] < -1e-6),
    ("loseA", lambda r: r["A_gap"] > 1e-6),
    ("all_beat", lambda r: r["all_beat"]),
    ("robust", lambda r: r["robust"]),
    ("pre", lambda r: r["t"] <= 91),
    ("late", lambda r: r["t"] >= 92),
]:
    for h in (0, 1, 3, 5, 10):
        subset = [r for r in decisions if func(r) and r["t"] + h <= 100]
        if subset:
            recovery.append(
                dict(
                    tag=tag,
                    h=h,
                    instant=mean(r["A_gap"] for r in subset),
                    relative_ce=mean(r[f"loss_diff_{h}"] for r in subset),
                    relative_pp=mean(r[f"top1_diff_{h}"] for r in subset),
                    absolute_pp=mean(r[f"top1_gap_{h}"] for r in subset),
                    **stats([r[f"loss_gap_{h}"] for r in subset]),
                )
            )
save("recovery", recovery)
pred = []
probes = []
for a in ["A", "G21"]:
    for r in read(out, a):
        probes.append(
            {
                "arm": a,
                "t": r["t"],
                "gap": r["G21"]["diag"] - r["A"]["diag"],
                "top1": (r["G21"]["correct"] - r["A"]["correct"]) / 25,
                "same_pick": int(r[a]["ids"] == r["actual"]["ids"]),
            }
        )
save("reciprocal", probes)
with np.load(out / "A.npz") as a, np.load(out / "G21.npz") as g:
    y = a["labels"]
    assert np.array_equal(y, g["labels"]) and len(y) == 10000
    for k in ["pruned_initial", "best", "last"]:
        u = a[k] == y
        v = g[k] == y
        b = int(sum(u & ~v))
        c = int(sum(v & ~u))
        p = min(
            1, 2 * sum(math.comb(b + c, j) for j in range(min(b, c) + 1)) / 2 ** (b + c)
        )
        pred.append(
            {
                "model": k,
                "A": sum(u) / 100,
                "G": sum(v) / 100,
                "both_right": sum(u & v),
                "A_only": b,
                "G_only": c,
                "both_wrong": sum(~u & ~v),
                "same_prediction": sum(a[k] == g[k]),
                "mcnemar": p,
                "ce_A": a[k + "_ce"].mean(),
                "ce_G": g[k + "_ce"].mean(),
            }
        )
save("predictions", pred)
