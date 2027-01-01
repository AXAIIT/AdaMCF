"""Run in output/phase13_seed42 after mirror. --three for the initial six trials."""

import csv
import json
import math
import sys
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


def select(z, w, used, layers, q):
    score = np.asarray(w, dtype=np.float32) @ z
    free = np.ones(len(score), bool)
    free[list(used)] = False
    for layer in layers:
        a = layer["start"]
        ix = a + np.flatnonzero(free[a : a + layer["size"]])
        if len(ix):
            free[ix[::-1][np.argmax(score[ix[::-1]])]] = False
    order = np.argsort(score, kind="stable")
    return sorted(order[free[order]][:q].tolist())


def win(delta):
    return {
        "win": sum(x > 1e-6 for x in delta),
        "tie": sum(abs(x) <= 1e-6 for x in delta),
        "loss": sum(x < -1e-6 for x in delta),
    }


p11 = Path("../phase11_seed42/full/56")
p12 = Path("../phase12_seed42/full")
trials = {k: Path("refit/full") / ("FT" + k) for k in "ABCS"}
trials.update(G21=p12 / "FT21", G66=p12 / "FT66")
if "--three" not in sys.argv:
    trials.update({k: Path("five/full") / k for k in ["A5", "C5", "S5", "D5"]})
repeat = "--repeat" in sys.argv
natural = "--natural" in sys.argv or repeat
seed = 42
if repeat:
    from cost56 import profile

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase14"))
    from panels import configs

    old = {
        "G21": p12 / "FT21",
        "CF": Path("../natural56_results/first/full/C"),
        "SF": Path("../natural56_results/extra/full/S"),
        "CP": Path("../params56_results/first/full/C"),
        "SP": Path("../params56_results/second/full/S"),
    }
    seeds = [42] if "--reference" in sys.argv else [42, 0, 1, 2, 123]
    trials = {
        f"{i}_{tag}": old[tag] if i == 42 else Path("full") / f"{i}_{tag}"
        for i in seeds
        for tag in configs
    }
    assert len(
        {
            (
                p11 / "G21/ids.npz" if i == 42 else trials[f"{i}_G21"] / "ids.npz"
            ).read_bytes()
            for i in seeds
        }
    ) == len(seeds)

if natural and not repeat:
    from cost56 import profile

    trials = {"G21": p12 / "FT21"}
    for assignment in sorted(Path(".").glob("*/assignments.json")):
        for arm, n in json.loads(assignment.read_bytes()).items():
            key = f"{arm}-{n}"
            assert key not in trials
            trials[key] = assignment.parent / "full" / arm
    assert {k[0] for k in trials} == set("ABCSG")
summary = []
curves = []
pairs = []
diagnostics = []
periods = []
candidates = []
acc = {}
warm = rows(p11 / "G21", "epochs")[:5]
for k, d in trials.items():
    base_arm = k.split("-")[0]
    reference = p11 / "G21"
    if repeat:
        i, tag = k.split("_")
        seed = int(i)
        base_arm, align, n = configs[tag]
        if seed != 42:
            reference = trials[f"{seed}_G21"]
        src = reference if tag == "G21" else d
        warm = rows(reference, "epochs")[:5]
    else:
        src = d if (k != "G21" if natural else k.endswith("5")) else p11 / k
        n = int(k.split("-")[1]) if natural and k != "G21" else 536
    extra = {}
    if natural:
        cfg = read(src, "meta")["config"]
        rate = cfg.get("group_rate", 0.5)
        assert int(rate * 1072) == n
        assert read(src, "meta")["weights"] == read(p11 / base_arm, "meta")["weights"]
        extra = dict(groups=n, rate=rate, actual=n / 1072)
    pr = read(d, "pruned")
    orig = read(src, "pruned")
    meta = read(src, "meta")
    assert (d / "status").read_text().strip() == "PASSED"
    assert (
        meta["checkpoint"]
        == read(d, "meta")["checkpoint"]
        == read(p11 / "G21", "meta")["checkpoint"]
    )
    assert meta["seed"] == read(d, "meta")["seed"] == seed
    assert (
        pr["selected"] == orig["selected"]
        and pr["pruned"]["top1"] == orig["pruned"]["top1"]
    )
    assert len(pr["selected"]) == n and pr["check"]["different"] == 0
    with np.load(src / "ids.npz") as u, np.load(reference / "ids.npz") as v:
        assert all(np.array_equal(u[a], v[a]) for a in v.files)
    for a, b in zip(rows(src, "epochs")[:5], warm):
        assert (
            abs(a["loss"] - b["loss"]) < 1e-5 and a["val"]["top1"] == b["val"]["top1"]
        )
    ft = [r for r in rows(d, "epochs") if r["stage"] == "ft"]
    assert len(ft) == 300
    for e, r in enumerate(ft):
        assert r["epoch"] == e + 1 and r["steps"] == 391 and r["n"] == 50000
        assert abs(r["lr"] - 0.015 * (1 + math.cos(math.pi * e / 300))) < 1e-10
        curves.append(
            {
                "arm": k,
                "epoch": e + 1,
                "lr": r["lr"],
                "train_loss": r["loss"],
                "test_loss": r["test"]["loss"],
                "top1": r["test"]["top1"],
                "seconds": r["seconds"],
            }
        )
    t = [r["test"]["top1"] for r in ft]
    acc[k] = t
    f = read(d, "final")
    assert (
        max(t) == f["best"]
        and t.index(max(t)) + 1 == f["best_epoch"]
        and t[-1] == f["last"]
    )
    th = read(d, "thop")
    assert th["dense"] == {"flops": 255231232, "params": 853018}
    if natural:
        widths = list(map(len, pr["widths"]))
        costs = profile(widths)
        assert all(costs[key] == v for key, v in th["compact"].items())
        extra.update(
            compact_F=costs.pop("flops"),
            compact_P=costs.pop("params"),
            widths=str(widths),
            **costs,
        )
        metric = "params" if "--params" in sys.argv else "flops"
        if repeat:
            assert meta["arm"] == base_arm
            assert (
                rate
                == {"G21": 0.5, "CF": 0.5215, "SF": 0.4655, "CP": 0.4907, "SP": 0.5159}[
                    tag
                ]
            )
            extra.update(seed=seed, tag=tag)
            metric = "params" if align == "params" else "flops"
        if base_arm != "G21":
            assert cfg.get("alignment", "flops") == metric
        key = metric + "_cut"
        extra.update(
            metric=metric,
            delta_pp=th[key]
            - read(trials[f"{seed}_G21"] if repeat else p12 / "FT21", "thop")[key],
        )
    ps = rows(src, "periods")
    assert len(ps) == 100
    weights = meta["weights"]
    used = set()
    prev = None
    for i, r in enumerate(ps):
        q = r["quota"]
        assert r["verified"] and r["period"] == i + 1 and q in (n // 100, n // 100 + 1)
        with np.load(src / f"scores/{i:03d}.npz") as score:
            z = score["z"]
            assert sorted(used) == sorted(score["used"].tolist())
        plans = [r["sets"][j] for j in r["map"]]
        assert len(plans) == len(weights)
        for j, (plan, w) in enumerate(zip(plans, weights)):
            assert select(z, w, used, meta["layers"], q) == plan["ids"]
            candidates.append(
                {
                    "arm": k,
                    "period": i + 1,
                    "index": j,
                    "weights": str(w),
                    "selected": int(j == r["winner"]),
                    "ids": str(plan["ids"]),
                    "search": mean(plan["search"]),
                    "held": mean(plan["held"]),
                    "damage": mean(plan["held"]) - mean(r["base"]),
                }
            )
        j = r["winner"]
        assert j == int(np.argmin([sum(t["search"]) for t in plans]))
        assert r["chosen"] == plans[j]["ids"] and r["alpha"] == weights[j]
        held = mean(plans[j]["held"])
        used.update(r["chosen"])
        assert len(used) == ((i + 1) * n + 50) // 100
        periods.append(
            {
                "arm": k,
                "period": i + 1,
                "weight": str(weights[j]),
                "unique": r["unique"],
                "switch": int(prev is not None and j != prev),
                "effective": int(
                    prev is not None and plans[prev]["ids"] != r["chosen"]
                ),
                "damage": held - mean(r["base"]),
                "search_fw": r["search_fw"],
                "decision_s": r["decision_s"],
            }
        )
        prev = j
        if base_arm in ("G21", "G66", "D5"):
            singles = [p for w, p in zip(weights, plans) if max(w) == 1]
            other = {name: r["sets"][idx] for name, idx in r["references"].items()}
            other["single"] = min(singles, key=lambda p: sum(p["search"]))
            for name, p in other.items():
                diagnostics.append(
                    {
                        "arm": k,
                        "period": i + 1,
                        "reference": name,
                        "gap": held - mean(p["held"]),
                        "swap": len(set(p["ids"]) - set(r["chosen"])),
                        "same": int(p["ids"] == r["chosen"]),
                    }
                )
    assert sorted(used) == pr["selected"]
    rr = periods[-100:]
    summary.append(
        dict(
            arm=k,
            **extra,
            flops=th["flops_cut"],
            params=th["params_cut"],
            pre=pr["pruned"]["top1"],
            best=max(t),
            epoch=t.index(max(t)) + 1,
            last=t[-1],
            tail10=mean(t[-10:]),
            tail50=mean(t[-50:]),
            above9340=sum(v > 93.40 for v in t),
            ft_seconds=sum(r["seconds"] for r in ft),
            damage=mean(r["damage"] for r in rr),
            distinct=len({r["weight"] for r in rr}),
            **{
                name: sum(r[name] for r in rr)
                for name in ["effective", "search_fw", "decision_s"]
            },
        )
    )
for a in [f"{i}_G21" for i in seeds] if repeat else ["G21", "G66", "D5"]:
    if a not in acc:
        continue
    for b, baseline in acc.items():
        if b == a or (repeat and b.split("_")[0] != a.split("_")[0]):
            continue
        for l, h in [
            (1, 100),
            (101, 200),
            (201, 250),
            (251, 300),
            (281, 300),
            (291, 300),
            (1, 300),
        ]:
            gaps = [
                round(x - y, 5) for x, y in zip(acc[a][l - 1 : h], baseline[l - 1 : h])
            ]
            pairs.append(
                dict(
                    arm=a,
                    baseline=b,
                    start=l,
                    end=h,
                    mean_pp=mean(gaps),
                    best_pp=round(max(acc[a]) - max(baseline), 4),
                    last_pp=round(acc[a][-1] - baseline[-1], 4),
                    **win(gaps),
                )
            )
for name, items in [
    ("results", summary),
    ("curves", curves),
    ("pairs", pairs),
    ("diagnostics", diagnostics),
    ("periods", periods),
    ("candidates", candidates),
]:
    save(name, items)
    print(name, len(items))
