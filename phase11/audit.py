"""Offline audit. Run from completed Seed 42 mirror."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np


def read(d, k):
    return json.loads((d / (k + ".json")).read_bytes())


def rows(d, k):
    return list(map(json.loads, (d / (k + ".jsonl")).read_bytes().splitlines()))


def save(k, v):
    with open(k + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=v[0])
        w.writeheader()
        w.writerows(v)


def gap(x, y):
    return round(x - y, 10)


def win(v):
    return {
        "win": sum(x < -1e-6 for x in v),
        "tie": sum(abs(x) <= 1e-6 for x in v),
        "loss": sum(x > 1e-6 for x in v),
    }


def select(z, w, used, layers, q):
    scores = np.asarray(w, np.float32) @ z
    free = np.ones(len(scores), bool)
    free[list(used)] = False
    for g in layers:
        a = g["start"]
        ix = np.flatnonzero(free[a : a + g["size"]]) + a
        if ix.size:
            free[ix[::-1][np.argmax(scores[ix[::-1]])]] = False
    rank = np.argsort(scores, kind="stable")
    return sorted(rank[free[rank]][:q].tolist())


stage = []
fixed = []
curves = []
detail = []
groups = []
ftstats = []
allruns = {}
for n in [56, 110]:
    root = Path("full") / str(n)
    ft_n = 100 if n == 56 else 240
    total = 536 if n == 56 else 1064
    ref = read(root / "C", "meta")
    c = ref["weights"][0]
    runs = {}
    for arm in ["C", "A", "B", "S", "G6", "G21", "G66"]:
        d = root / arm
        meta = read(d, "meta")
        final = read(d, "final")
        pr = read(d, "pruned")
        es = rows(d, "epochs")
        ps = rows(d, "periods")
        bank = meta["weights"]
        layers = meta["layers"]
        assert (
            meta["seed"] == 42
            and not meta["smoke"]
            and meta["checkpoint"] == ref["checkpoint"]
        )
        assert (
            (d / "status").read_text().strip() == "PASSED"
            and len(ps) == 100
            and len(es) == 105 + ft_n
        )
        with np.load(root / "C/ids.npz") as a, np.load(d / "ids.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files)
            assert np.array_equal(
                np.sort(np.concatenate([a[k].flatten() for k in a.files])),
                np.arange(50000),
            )
        if arm == "C":
            warm = es[:5]
        assert all(
            abs(x["loss"] - y["loss"]) < 1e-5 and x["val"]["top1"] == y["val"]["top1"]
            for x, y in zip(es, warm)
        )
        used = set()
        prev = None
        records = []
        for i, r in enumerate(ps):
            with np.load(d / f"scores/{i:03d}.npz") as f:
                assert sorted(used) == sorted(f["used"].tolist())
                z = f["z"]
            q = r["quota"]
            mp = r["map"]
            st = r["sets"]
            j = r["winner"]
            assert (
                r["verified"]
                and r["period"] == i + 1
                and len(mp) == len(bank)
                and r["alpha"] == bank[j]
            )
            assert all(
                select(z, w, used, layers, q) == st[k]["ids"] for w, k in zip(bank, mp)
            )
            assert select(z, c, used, layers, q) == st[r["references"]["C"]]["ids"]
            search = [mean(st[k]["search"]) for k in mp]
            held = [mean(st[k]["held"]) for k in mp]
            assert j == int(np.argmin(search)) and st[mp[j]]["ids"] == r["chosen"]
            used.update(r["chosen"])
            assert len(used) == ((i + 1) * total + 50) // 100

            def delta(k, held=held, j=j):
                return held[j] - held[k]

            tied = sum(mean(t["search"]) == search[j] for t in st[: r["unique"]])
            sw = prev is not None and prev != j
            eff = sw and mp[prev] != mp[j]
            refset = st[r["references"]["C"]]
            data = {
                "net": n,
                "arm": arm,
                "period": i + 1,
                "L": bank[j][0],
                "Act": bank[j][1],
                "GW": bank[j][2],
                "winner": j,
                "unique": r["unique"],
                "alias": mp.count(mp[j]),
                "ties": tied,
                "switch": int(sw),
                "effective": int(eff),
                "strict_switch": int(eff and search[j] < search[prev]),
                "swaps_C": len(set(r["chosen"]) - set(refset["ids"])),
                "held": held[j],
                "base": mean(r["base"]),
                "delta_C": held[j] - mean(refset["held"]),
                "delta_A": held[j] - mean(st[r["references"]["A"]]["held"]),
                "delta_B": held[j] - mean(st[r["references"]["B"]]["held"]),
                "delta_prev": delta(prev) if prev is not None else None,
                "search_prev": search[j] - search[prev] if prev is not None else None,
                "search_C": search[j] - mean(refset["search"])
                if refset["search"]
                else None,
                "shared": sum(
                    u >= layers[-3]["start"] - (24 if n == 56 else 0)
                    for u in r["chosen"]
                ),
                "decision_s": r["decision_s"],
            }
            if arm == "G21" and n == 110 and 2027 in refset["ids"]:
                alternatives = [t for t in st[: r["unique"]] if 2027 not in t["ids"]]

                def distance(t, reference=frozenset(refset["ids"])):
                    return len(set(t["ids"]) - reference)

                nearest = min(alternatives, key=distance)
                data.update(
                    C_2027=1,
                    nearest_distance=distance(nearest),
                    nearest_gap=mean(nearest["held"]) - mean(refset["held"]),
                )
            else:
                data.update(C_2027=0, nearest_distance=None, nearest_gap=None)
            prev = j
            detail.append(data)
            records.append(data)
        assert sorted(used) == pr["selected"]
        ft = es[105:]
        cfg = meta["config"]["finetune"]
        assert all(
            e["epoch"] == i + 1
            and e["n"] == 50000
            and e["lr"] == next(l for a, b, l in cfg["lr_ranges"] if a <= i + 1 <= b)
            for i, e in enumerate(ft)
        )
        assert sum(e["steps"] for e in ft) == cfg["steps"]
        top = [e["test"]["top1"] for e in ft]
        assert (
            top[-1] == final["last"]
            and max(top) == final["best"]
            and top.index(max(top)) + 1 == final["best_epoch"]
        )
        runs[arm] = {
            "ps": ps,
            "top": top,
            "ft": ft,
            "pr": pr,
            "records": records,
            "bank": bank,
        }
        groups.append(
            dict(
                net=n,
                arm=arm,
                dense=meta["dense"]["top1"],
                pruned=pr["pruned"]["top1"],
                **final,
                final_loss=ft[-1]["test"]["loss"],
                **pr["compact"],
                cut=100 * (1 - pr["compact"]["macs"] / meta["initial"]["macs"]),
                **pr["check"],
                distinct=len({x["winner"] for x in records}),
                **{
                    k: sum(x[k] for x in records)
                    for k in (
                        "switch",
                        "effective",
                        "strict_switch",
                        "shared",
                        "decision_s",
                    )
                },
                **{
                    k: sum(x[k] for x in ps)
                    for k in ("score_s", "diagnostic_s", "search_fw", "extra_fw")
                },
            )
        )
        for l, h in [(1, 100), (1, 25), (26, 50), (51, 75), (76, 100)]:
            t = records[l - 1 : h]
            v = [x["delta_C"] for x in t]
            e = [x["delta_prev"] for x in t if x["effective"]]
            stage.append(
                dict(
                    net=n,
                    arm=arm,
                    start=l,
                    end=h,
                    **{
                        k: mean(x[k] for x in t)
                        for k in (
                            "L",
                            "Act",
                            "GW",
                            "unique",
                            "delta_C",
                            "delta_A",
                            "delta_B",
                            "held",
                            "base",
                        )
                    },
                    different=sum(x["swaps_C"] > 0 for x in t),
                    swaps=sum(x["swaps_C"] for x in t),
                    **win(v),
                    effective=len(e),
                    prev_gap=mean(e) if e else None,
                    prev_win=win(e)["win"],
                    pure=sum(max(x["L"], x["Act"], x["GW"]) == 1 for x in t),
                    ambiguous=sum(x["ties"] > 1 or x["alias"] > 1 for x in t),
                )
            )
    g = runs["G21"]
    for a, v in runs.items():
        for e, (x, y) in enumerate(zip(v["ft"], runs["C"]["ft"]), 1):
            curves.append(
                {
                    "net": n,
                    "arm": a,
                    "epoch": e,
                    "lr": x["lr"],
                    "top1": x["test"]["top1"],
                    "loss": x["test"]["loss"],
                    "gap_C": gap(x["test"]["top1"], y["test"]["top1"]),
                }
            )
    for l, h in (
        [(1, 10), (11, 60), (61, 80), (81, 100)]
        if n == 56
        else [(1, 10), (11, 150), (151, 180), (181, 210), (211, 240)]
    ) + [(ft_n - 9, ft_n), (1, ft_n)]:
        x = np.array(g["top"][l - 1 : h])
        y = np.array(runs["C"]["top"][l - 1 : h])
        ftstats.append(
            dict(
                net=n,
                start=l,
                end=h,
                G21=x.mean(),
                C=y.mean(),
                delta=(x - y).mean(),
                **win(y - x),
            )
        )
    search = np.array(
        [[mean(r["sets"][k]["search"]) for k in r["map"]] for r in g["ps"]]
    )
    held = np.array([[mean(r["sets"][k]["held"]) for k in r["map"]] for r in g["ps"]])
    ii = np.arange(100)
    dy = held[ii, search.argmin(1)]
    for j, w in enumerate(g["bank"]):
        fixed.append(
            dict(
                net=n,
                weight=str(w),
                C=int(w == c),
                times=int(sum(search.argmin(1) == j)),
                search=search[:, j].mean(),
                held=held[:, j].mean(),
                dynamic_gap=(dy - held[:, j]).mean(),
                **win(dy - held[:, j]),
            )
        )
    for block in range(4):
        test = ii // 25 == block
        j = int(search[~test].mean(0).argmin())
        for i in ii[test]:
            g["records"][i].update(
                block_rule=str(g["bank"][j]), block_gap=dy[i] - held[i, j]
            )
    allruns[n] = runs
for x in detail:
    x.setdefault("block_rule", "")
    x.setdefault("block_gap", "")
for k, t in [
    ("period_audit", detail),
    ("stages", stage),
    ("fixed_replay", fixed),
    ("curves", curves),
    ("recovery", ftstats),
    ("endpoints", groups),
]:
    save(k, t)
print(
    "Verified",
    len(detail),
    len(curves),
    sum(len(x["bank"]) * 100 for a in allruns.values() for x in a.values()),
)
