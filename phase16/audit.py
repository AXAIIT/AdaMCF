"""Analyze phase16 in output/scale_training. --refs checks historical runs."""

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


stages = {"A": [], "B": [2], "C": [1], "D": [10], "E": [1, 2, 5, 10], "F": [2, 5, 10]}


def replay(ps, arm):
    live = list(range(len(ps)))
    path = []
    used = 0
    if len(live) > 1:
        prev = 0
        for end in stages[arm]:
            used += (end - prev) * len(live) * 4
            ranks = sorted(live, key=lambda j: sum(ps[j]["search"][: end * 4]))
            assert all(len(ps[j]["search"]) >= end * 4 for j in live)
            keep = 1 if end == stages[arm][-1] else max(2, (len(live) + 1) // 2)
            live = sorted(ranks[:keep])
            path.append(live)
            prev = end
    assert len(live) == 1
    return live[0], path, used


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


summary = []
curves = []
periods = []
candidates = []
replays = []
selections = {}
for net in [56, 110]:
    ref = Path("../phase11_seed42/full") / str(net) / "G21"
    original = read(ref, "meta")
    budget = sum(original["quotas"])
    assert budget == (536 if net == 56 else 1064)
    dense = profile([a["size"] for a in original["layers"]], net)
    assert all(dense[k] == v for k, v in original["initial"].items())
    for arm in "C" if "--refs" in sys.argv else "ABCDEF":
        d = ref if arm == "C" else Path("full") / f"{net}_{arm}"
        ft = Path("../phase12_seed42/full/FT21") if arm == "C" and net == 56 else d
        for root in [d, ft]:
            assert (root / "status").read_text().strip() == "PASSED"
        m = read(d, "meta")
        assert (
            m["seed"] == 42
            and m["checkpoint"] == original["checkpoint"]
            and m["quotas"] == original["quotas"]
        )
        assert m["weights"] == (
            [[0, 0.5, 0.5]]
            if arm == "A"
            else [[0, i / 10, (10 - i) / 10] for i in range(3, 8)]
            if arm == "B"
            else original["weights"]
        )
        with np.load(d / "ids.npz") as a, np.load(ref / "ids.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in b.files)
        hist = rows(d, "epochs")
        for a, b in zip(hist[:5], rows(ref, "epochs")[:5]):
            assert (
                abs(a["loss"] - b["loss"]) < 1e-5
                and a["val"]["top1"] == b["val"]["top1"]
            )
        assert [e["stage"] for e in hist[:105]] == ["warm"] * 5 + ["prune"] * 100
        for e in hist[:105]:
            curves.append(
                dict(
                    net=net,
                    arm=arm,
                    stage=e["stage"],
                    epoch=e["epoch"],
                    lr=e["lr"],
                    train_loss=e["loss"],
                    seconds=e["seconds"],
                    split="val",
                    **e["val"],
                )
            )
        used = set()
        ps = rows(d, "periods")
        assert len(ps) == 100
        pr = read(d, "pruned")
        assert (
            pr["check"]["different"] == 0
            and pr["selected"] == read(ft, "pruned")["selected"]
        )
        prev = None
        for i, r in enumerate(ps):
            q = r["quota"]
            assert q == original["quotas"][i] and r["verified"] and r["period"] == i + 1
            with np.load(d / f"scores/{i:03d}.npz") as z:
                assert sorted(used) == sorted(z["used"].tolist())
                for j, w in enumerate(m["weights"]):
                    c = r["sets"][r["map"][j]]
                    assert select(z["z"], w, used, m["layers"], q) == c["ids"]
                    candidates.append(
                        {
                            "net": net,
                            "arm": arm,
                            "period": i + 1,
                            "index": j,
                            "weight": str(w),
                            "structure": r["map"][j],
                            "ids": str(c["ids"]),
                            "images": 125 * len(c["search"]),
                            "search": mean(c["search"]),
                            "diag": mean(c["held"]),
                            "chosen": int(j == r["winner"]),
                        }
                    )
            unique = r["sets"][: r["unique"]]
            j, trace, fw = replay(unique, arm)
            assert (
                r["map"].index(j) == r["winner"]
                and unique[j]["ids"] == r["chosen"]
                and fw == r["search_fw"]
            )
            rounds = r.get("rounds", [])
            if arm != "C":
                assert trace == [b["kept"] for b in rounds] and r["order"] == [
                    (i + k) % 10 for k in range(10)
                ]
                assert not fw or fw == sum(len(t["search"]) for t in unique)
            loss = mean(unique[j]["held"])
            if arm == "D":
                for other in "CEF":
                    a, path, fw2 = replay(unique, other)
                    replays.append(
                        {
                            "net": net,
                            "arm": other,
                            "period": i + 1,
                            "match": int(a == j),
                            "fw": fw2,
                            "full_fw": fw,
                            "diag_gap": mean(unique[a]["held"]) - loss,
                            "swap": len(set(unique[a]["ids"]) - set(r["chosen"])),
                            "lost_at": next(
                                (
                                    end * 500
                                    for end, L in zip(stages[other], path)
                                    if j not in L
                                ),
                                0,
                            ),
                        }
                    )
            used.update(r["chosen"])
            assert len(used) == sum(original["quotas"][: i + 1])
            periods.append(
                {
                    "net": net,
                    "arm": arm,
                    "period": i + 1,
                    "q": q,
                    "weight": str(r["alpha"]),
                    "chosen": str(r["chosen"]),
                    "unique": len(unique),
                    "search_fw": fw,
                    "base": mean(r["base"]),
                    "damage": loss - mean(r["base"]),
                    "decision": r["decision_s"],
                    "diagnostics": r["diagnostic_s"],
                    "score": r["score_s"],
                    "generation": r["generation_s"],
                    "gpu_s": sum(a["gpu_ms"] for a in rounds) / 1000
                    if arm != "C"
                    else "",
                    "rounds": str(rounds),
                    "effective": int(
                        prev is not None
                        and r["sets"][r["map"][prev]]["ids"] != r["chosen"]
                    ),
                }
            )
            prev = r["winner"]
        assert sorted(used) == pr["selected"]
        selections[net, arm] = used
        compact = profile(list(map(len, pr["widths"])), net)
        assert all(compact[k] == v for k, v in pr["compact"].items())
        if net == 56:
            assert compact["flops"] == read(ft, "thop")["compact"]["flops"]
        es = [e for e in rows(ft, "epochs") if e["stage"] == "ft"]
        assert len(es) == (300 if net == 56 else 240)
        for i, e in enumerate(es):
            lr = (
                0.015 * (1 + math.cos(math.pi * i / 300))
                if net == 56
                else next(
                    v
                    for l, h, v in original["config"]["finetune"]["lr_ranges"]
                    if l <= i + 1 <= h
                )
            )
            assert (
                abs(e["lr"] - lr) < 1e-10
                and e["epoch"] == i + 1
                and e["n"] == 50000
                and e["steps"] == (391 if net == 56 else 782)
            )
            curves.append(
                dict(
                    net=net,
                    arm=arm,
                    stage="ft",
                    epoch=i + 1,
                    lr=e["lr"],
                    train_loss=e["loss"],
                    seconds=e["seconds"],
                    split="test",
                    **e["test"],
                )
            )
        acc = [e["test"]["top1"] for e in es]
        final = read(ft, "final")
        assert (
            final["best"] == max(acc)
            and final["last"] == acc[-1]
            and final["best_epoch"] == acc.index(max(acc)) + 1
        )
        rr = periods[-100:]
        summary.append(
            dict(
                net=net,
                arm=arm,
                groups=len(used),
                rev=m["rev"],
                gpu=m["gpu"],
                pre=pr["pruned"]["top1"],
                best=max(acc),
                epoch=final["best_epoch"],
                last=acc[-1],
                tail10=mean(acc[-10:]),
                tail50=mean(acc[-50:]),
                damage=mean(a["damage"] for a in rr),
                Fcut=100 * (1 - compact["flops"] / dense["flops"]),
                Pcut=100 * (1 - compact["params"] / dense["params"]),
                **compact,
                fw=sum(t["search_fw"] for t in rr),
                gpu_s=sum(t["gpu_s"] for t in rr) if arm != "C" else "",
                decision=sum(t["decision"] for t in rr),
                diagnostics=sum(t["diagnostics"] for t in rr),
                effective=sum(t["effective"] for t in rr),
                warm_prune_s=sum(t["seconds"] for t in hist[:105]),
                ft_s=sum(t["seconds"] for t in es),
            )
        )
for row in summary:
    row["changes_from_D"] = (
        len(selections[row["net"], row["arm"]] - selections[row["net"], "D"])
        if "--refs" not in sys.argv
        else ""
    )
for name, items in [
    ("results", summary),
    ("periods", periods),
    ("candidates", candidates),
    ("curves", curves),
    ("replay", replays),
]:
    if items:
        save(name, items)
        print(name, len(items))
