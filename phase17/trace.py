"""Historical trajectory audit. Run in output/scale_cause."""

import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np


def read(d, name):
    return json.loads((d / (name + ".json")).read_bytes())


def rows(d, name):
    return list(map(json.loads, (d / (name + ".jsonl")).read_bytes().splitlines()))


def save(name, data):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def profile(widths, net):
    n = 9 if net == 56 else 18
    classes = 10 if net == 56 else 100
    previous = widths[3 * n]
    mac = bn = p = 0
    for i, h in enumerate([32, 16, 8]):
        out = widths[3 * n + i]
        kernel = 27 * previous if i == 0 else 0
        b = previous if i == 0 else 0
        if net == 110 and i > 0:
            kernel += previous * out
            b += out
        for v in widths[i * n : (i + 1) * n]:
            kernel += 9 * (previous + out) * v
            b += v + out
            previous = out
        mac += kernel * h * h
        bn += b * h * h
        p += kernel + 2 * b
    mac += classes * previous
    return {
        "macs": mac,
        "params": p + classes * (previous + 1),
        "flops": 2 * mac + 8 * bn,
    }


root = Path("../scale_training")
first = []
trace = []
budget = []

sim = []
groups = []
alllayers = []
for net in (56, 110):
    n = 9 if net == 56 else 18
    paths = {
        a: root / "full" / f"{net}_{a}"
        if a != "C"
        else Path("../phase11_seed42/full") / str(net) / "G21"
        for a in "ABCDEF"
    }
    layers = read(paths["D"], "meta")["layers"]
    dense = profile([g["size"] for g in layers], net)
    ps = {a: rows(d, "periods") for a, d in paths.items()}
    hist = {a: rows(d, "epochs") for a, d in paths.items()}
    removed = {}

    def resource(ids, layers=layers, net=net, dense=dense, n=n):
        w = [
            g["size"] - sum(g["start"] <= v < g["start"] + g["size"] for v in ids)
            for g in layers
        ]
        costs = profile(w, net)
        return {
            "F": 100 * (1 - costs["flops"] / dense["flops"]),
            "P": 100 * (1 - costs["params"] / dense["params"]),
            "h1": sum(w[:n]),
            "h2": sum(w[n : n * 2]),
            "h3": sum(w[n * 2 : n * 3]),
            "o1": w[-3],
            "o2": w[-2],
            "o3": w[-1],
        }

    for a in paths:
        deleted = {}
        for i, r in enumerate(ps[a], 1):
            deleted.update(dict.fromkeys(r["chosen"], i))
            info = resource(deleted)
            budget.append(
                dict(
                    net=net,
                    arm=a,
                    period=i,
                    **info,
                    shared=str(sorted(v for v in deleted if v >= 112 * n)),
                )
            )
        removed[a] = deleted
        assert sorted(deleted) == read(paths[a], "pruned")["selected"]
        for g, x in zip(layers, read(paths[a], "pruned")["widths"]):
            alllayers.append(
                {
                    "net": net,
                    "arm": a,
                    "name": g["names"][0],
                    "width": len(x),
                    "ids": str(x),
                }
            )
    for a in "EF":
        p = ps[a]
        d = ps["D"]
        k = next(i for i in range(100) if d[i]["chosen"] != p[i]["chosen"])
        for arm in (a, "D"):
            with np.load(paths[arm] / f"scores/{k:03d}.npz") as f:
                if arm == a:
                    z = f["z"]
                else:
                    assert np.array_equal(z, f["z"])
        old = {v for v, t in removed[a].items() if t <= k}
        assert old == {v for v, t in removed["D"].items() if t <= k}
        for arm, other in [(a, "D"), ("D", a)]:
            r = ps[arm][k]
            pool = d[k]["sets"][: d[k]["unique"]]
            j = next(j for j, c in enumerate(pool) if c["ids"] == r["chosen"])
            assert pool[j]["held"] == r["sets"][r["map"][r["winner"]]]["held"]
            ranking = []
            for b in [1, 2, 5, 10]:
                losses = [sum(c["search"][: 4 * b]) for c in pool]
                ranking.append(1 + sum(v < losses[j] for v in losses))
            first.append(
                dict(
                    net=net,
                    comparison=a,
                    arm=arm,
                    period=k + 1,
                    alpha=str(r["alpha"]),
                    ranks=str(ranking),
                    unique=len(pool),
                    search=mean(pool[j]["search"]),
                    damage=mean(pool[j]["held"]) - mean(r["base"]),
                    only=str(sorted(set(r["chosen"]) - set(ps[other][k]["chosen"]))),
                    **resource(old | set(r["chosen"])),
                )
            )
            for v in sorted(set(r["chosen"]) - set(ps[other][k]["chosen"])):
                for g in layers:
                    if g["start"] <= v < g["start"] + g["size"]:
                        groups.append(
                            {
                                "net": net,
                                "comparison": a,
                                "arm": arm,
                                "period": k + 1,
                                "id": v,
                                "layer": g["names"][0],
                                "channel": v - g["start"],
                                "other_deleted": removed[other].get(v, "kept"),
                                "L1": z[0, v],
                                "act": z[1, v],
                                "gw": z[2, v],
                            }
                        )
        for i in range(k - 1, 100):
            t = hist[a][5 + i]["val"]
            u = hist["D"][5 + i]["val"]
            ids = {v for v, t0 in removed[a].items() if t0 <= i + 1}
            base = {v for v, t0 in removed["D"].items() if t0 <= i + 1}
            ra = resource(ids)
            rd = resource(base)
            trace.append(
                {
                    "net": net,
                    "arm": a,
                    "period": i + 1,
                    "offset": i - k,
                    "val": t["top1"],
                    "D": u["top1"],
                    "gap": t["top1"] - u["top1"],
                    "loss_gap": t["loss"] - u["loss"],
                    "swaps": len(ids - base),
                    "Fgap": ra["F"] - rd["F"],
                    "Pgap": ra["P"] - rd["P"],
                }
            )
    for i, r in enumerate(ps["D"]):
        old = {v for v, t in removed["D"].items() if t <= i}
        pool = r["sets"][: r["unique"]]
        costs = np.array([c["search"] for c in pool])
        if len(pool) > 1:
            assert costs.shape == (len(pool), 40)
        else:
            costs = np.tile(costs, (1, 10))
        costs = costs.reshape(len(pool), 10, 4).mean(2)
        diag = np.array([mean(t["held"]) for t in pool])
        winner = costs.mean(1).argmin()
        assert pool[winner]["ids"] == r["chosen"]
        options = {k: resource(old | set(c["ids"])) for k, c in enumerate(pool)}
        for name, js in [
            ("500", [costs[:, 0].argmin()]),
            ("1000", [costs[:, :2].mean(1).argmin()]),
            (
                "1000_all",
                [
                    costs[:, list(pair)].mean(1).argmin()
                    for pair in combinations(range(10), 2)
                ],
            ),
            ("E", []),
            ("F", []),
        ]:
            if not js:
                live = list(range(len(pool)))
                for b in [1, 2, 5, 10] if name == "E" else [2, 5, 10]:
                    live = sorted(
                        sorted(live, key=lambda j: sum(pool[j]["search"][: 4 * b]))[
                            : 1 if b == 10 else max(2, (len(live) + 1) // 2)
                        ]
                    )
                js = live
            for j in js:
                sim.append(
                    {
                        "net": net,
                        "period": i + 1,
                        "arm": name,
                        "match": int(j == winner),
                        "swap": len(set(pool[j]["ids"]) - set(r["chosen"])),
                        "gap": diag[j] - diag[winner],
                        "Fgap": options[j]["F"] - options[winner]["F"],
                        "Pgap": options[j]["P"] - options[winner]["P"],
                    }
                )
for name, items in [
    ("first", first),
    ("groups", groups),
    ("recovery", trace),
    ("budget", budget),
    ("layers", alllayers),
    ("simulation", sim),
]:
    save(name, items)

matches = []
for net in (56, 110):
    for a in ("E", "F"):
        for tol in (0.25, 0.5, 1.1):
            selected = [
                r
                for r in trace
                if r["net"] == net
                and r["arm"] == a
                and r["offset"] >= 0
                and max(abs(r["Fgap"]), abs(r["Pgap"])) <= tol
            ]
            matches.append(
                {
                    "net": net,
                    "arm": a,
                    "tolerance": tol,
                    "count": len(selected),
                    "last": selected[-1]["period"],
                    "val_gap": mean(r["gap"] for r in selected),
                    "loss_gap": mean(r["loss_gap"] for r in selected),
                }
            )
save("matches", matches)
