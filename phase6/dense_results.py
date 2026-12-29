"""Summarize the phase9 archive. No model imports."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from dense_frozen import jobs, names, spec, tags


def save(name, rows):
    with open(name + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def avg(rows, k):
    return mean(float(x[k]) for x in rows)


def rank(v):
    _, ix, n = np.unique(v, return_counts=True, return_inverse=True)
    return (np.cumsum(n) - n / 2)[ix]


def group(rows, keys):
    res = {}
    for r in rows:
        res.setdefault(tuple(r[k] for k in keys), []).append(r)
    return res


candidates = []
selected = []
pairs = []
ranks = []
audit = []
singles = []
for depth, seed in jobs:
    d = Path(f"{depth}_{seed}")
    r = json.loads((d / "data.json").read_bytes())
    head = {"net": depth, "seed": seed}
    a = np.load(d / "scores.npz")
    assert len(set(a["ids"])) == 1500
    z = a["z"]
    assert z.shape == (9, r["count"])
    m = np.array(r["metrics"])
    assert np.isfinite(m).all() and m.shape == (len(r["sets"]), 2, 8)
    values = m.reshape(len(m), 2, 2, 4).mean(3)
    base = np.array(r["baseline"]).reshape(2, 2, 4).mean(2)
    assert len(r["plans"]) == 1630 * len(r["budgets"])
    assert {x[-1] for x in r["plans"]} == set(range(len(m)))
    audit.append(
        dict(
            **head,
            batch=r["batch"],
            distinct=len(m),
            plans=len(r["plans"]),
            checkpoint=r["checkpoint"],
            base_ce=base[0, 1],
            base_acc=base[1, 1],
        )
    )
    rules = {}
    for tag, src, name, q, k in r["plans"]:
        w = np.array(spec["bank"][name], np.float32)
        w[tags[tag]] = 0
        w /= w.sum()
        assert len(set(r["sets"][k])) == q
        cand = dict(
            **head,
            q=q,
            tag=tag,
            source=src,
            rule=name,
            wL=w[0],
            wR=w[1],
            w3=w[2],
            wF=w[3],
            wG=w[4],
            structure=k,
            ids=" ".join(map(str, r["sets"][k])),
            shared=sum(i >= r["internal"] for i in r["sets"][k]),
            search=values[k, 0, 0],
            held=values[k, 0, 1],
            damage=values[k, 0, 1] - base[0, 1],
            acc=values[k, 1, 1],
            drop=base[1, 1] - values[k, 1, 1],
            **{f"ce{i + 1}": x for i, x in enumerate(m[k, 0])},
            **{f"acc{i + 1}": x for i, x in enumerate(m[k, 1])},
        )
        candidates.append(cand)
        rules.setdefault((q, tag, src), {})[name] = cand
    for q in r["budgets"]:
        for src, idx in [("Reuse", 5), ("Clean", 7), ("Aug", 6), ("Cal500", 8)]:
            act = rules[q, "Q5-A", src]["Cos"]
            ref = rules[q, "Q5-A", "Cal500"]["Cos"]
            ranks.append(
                dict(
                    **head,
                    q=q,
                    source=src,
                    rho=np.corrcoef(rank(z[idx]), rank(z[8]))[0, 1],
                    overlap=len(set(act["ids"].split()) & set(ref["ids"].split())) / q,
                    damage=act["damage"],
                    drop=act["drop"],
                    lr_rho=np.corrcoef(rank(z[0]), rank(z[1]))[0, 1],
                    fg_rho=np.corrcoef(rank(z[3]), rank(z[4]))[0, 1],
                )
            )
        for k, name in enumerate(names[-5:]):
            t = rules[q, "Q5-O", "Cos"][name]
            singles.append(
                dict(
                    **head,
                    q=q,
                    criterion=name,
                    damage=t["damage"],
                    drop=t["drop"],
                    shared=t["shared"],
                )
            )
        for pool, b in [
            ("mixed", names[:53]),
            ("all", names),
            ("single", names[53:]),
            ("equal", ["equal"]),
            ("M5", ["random1", "random21", "random10", "random15", "random20"]),
        ]:
            record = {}
            for (budget, tag, src), bank in rules.items():
                if budget != q:
                    continue
                opts = [bank[v] for v in names if v in bank and v in b]
                v = min(opts, key=lambda t: t["search"])
                record[tag, src] = v
                selected.append(
                    dict(
                        **head,
                        q=q,
                        pool=pool,
                        tag=tag,
                        source=src,
                        n=len(opts),
                        unique=len({x["structure"] for x in opts}),
                        winner=v["rule"],
                        structure=v["structure"],
                        search=v["search"],
                        held=v["held"],
                        damage=v["damage"],
                        drop=v["drop"],
                        shared=v["shared"],
                        oracle=min(x["damage"] for x in opts),
                    )
                )
            for src in ["Reuse", "Aug", "Clean", "Cal500"]:
                contrasts = [
                    ("Q5-A", "Q5-O"),
                    ("Q4-A", "Q5-A"),
                    ("Q4-B", "Q5-A"),
                    ("Q4-A", "Q4-B"),
                    ("Q3-A", "Q4-A"),
                    ("Q3-B", "Q4-B"),
                    ("Q2-A", "Q3-A"),
                    ("Q1-A", "Q2-A"),
                ]
                tests = [
                    (l, src, h, "Cos" if h == "Q5-O" else src) for l, h in contrasts
                ]
                if src != "Cal500":
                    tests.extend(
                        (tag, src, tag, "Cal500") for tag in tags if tag != "Q5-O"
                    )
                if src == "Reuse":
                    tests.extend(
                        (tag, src, tag, "Aug") for tag in tags if tag != "Q5-O"
                    )
                for l, u, h, v in tests:
                    left, right = record[l, u], record[h, v]
                    pairs.append(
                        dict(
                            **head,
                            q=q,
                            pool=pool,
                            left=l,
                            right=h,
                            source=u,
                            ref=v,
                            held=left["held"] - right["held"],
                            acc=left["acc"] - right["acc"],
                            swaps=len(
                                set(left["ids"].split()) - set(right["ids"].split())
                            ),
                        )
                    )
for name, rows in [
    ("candidates", candidates),
    ("selected", selected),
    ("pairs", pairs),
    ("audit", audit),
    ("single", singles),
    ("rank", ranks),
]:
    save(name, rows)
for name, data, ks, metrics in [
    ("effects", pairs, "net q pool left right source ref", "held acc swaps"),
    (
        "performance",
        selected,
        "net q pool tag source",
        "n unique damage drop shared oracle",
    ),
    ("reuse", ranks, "net q source", "rho overlap damage drop lr_rho fg_rho"),
    ("criteria", singles, "net q criterion", "damage drop shared"),
]:
    keys = ks.split()
    results = []
    for key, values in group(data, keys).items():
        assert len(values) == 5
        row = dict(zip(keys, key)) | {k: avg(values, k) for k in metrics.split()}
        if name == "effects":
            a = np.array([v["held"] for v in values])
            row.update(
                wins=sum(a < 0), ties=sum(a == 0), losses=sum(a > 0), sd=a.std(ddof=1)
            )
        results.append(row)
    save(name, results)
print(len(candidates), sum(x["distinct"] for x in audit))
