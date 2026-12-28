"""Run from output/frozen_three. Search uses only search labels."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from frozen_policies import keys, load, models, pools, seeds

out = Path("transfer01")
qs = [10, 11, 53, 106, 213, 426]
large = qs[2:]


def write(name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def avg(t, k):
    v = [r[k] for r in t if r[k] is not None]
    return float(np.mean(v)) if v else None


def group(name, t, cols, metrics):
    def key(r):
        return tuple(r[k] for k in cols)

    rows = []
    for v, g in itertools.groupby(sorted(t, key=key), key):
        u = list(g)
        rows.append(
            {
                **dict(zip(cols, v)),
                **{k: avg(u, k) for k in metrics},
                "n": len(u),
                "valid": sum(row[metrics[0]] is not None for row in u),
            }
        )
    write(name, rows)


def rank(x):
    _, i, n = np.unique(np.round(x, 6), return_inverse=True, return_counts=True)
    return (np.cumsum(n) - n * 0.5)[i.ravel()]


def rho(x, y):
    a, b = rank(x), rank(y)
    if np.ptp(x) <= 1e-6 or np.ptp(y) <= 1e-6 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def family(k):
    if k in keys:
        return "single"
    if k.startswith("local"):
        return k.split("_")[0]
    if k.startswith("random"):
        return "random"
    return "equal"


class Data:
    def __init__(self):
        self.rows = {}
        self.x = {}
        self.names = None
        self.tests = {}
        for m in models:
            d = load(m)
            for s in seeds:
                names = pools(d[11][s])["expanded"]
                if self.names is None:
                    self.names = names
                assert self.names == names
                d.setdefault(10, {})[s] = {
                    r["rule"]: r
                    for r in map(
                        json.loads,
                        (out / f"ten_{m}_{s}.jsonl").read_text().splitlines(),
                    )
                }
                for q in qs:
                    v = [d[q][s][k] for k in names]
                    self.rows[m, s, q] = v
                    self.x[m, s, q] = {
                        a: np.array([np.mean(r[a]) for r in v])
                        for a in ["search", "diag", "val", "acc"]
                    }
                    for i, r in enumerate(v):
                        assert (
                            len(r["plan"]) == q
                            and r["alpha"] == d[11][s][names[i]]["alpha"]
                        )
                        if q != 10:
                            assert set(d[10][s][names[i]]["plan"]) <= set(r["plan"])
        for f in Path(".").rglob("compact_*.jsonl"):
            for r in map(json.loads, f.read_text().splitlines()):
                key = (r["label"], tuple(r["plan"]))
                if key in self.tests:
                    assert r == self.tests[key]
                self.tests[key] = r

    def pick(self, h, pool):
        x = self.x[h]["search"]
        return min(pool, key=lambda k: (x[k], k))

    def cost(self, h, pool):
        return len({tuple(self.rows[h][i]["plan"]) for i in pool})

    def compare(self, h, i, ref=0):
        x = self.x[h]
        plans = self.rows[h]
        a = tuple(plans[i]["plan"])
        b = tuple(plans[ref]["plan"])
        u, v = [self.tests.get((h[0], p)) for p in (a, b)]
        return {
            "changed": int(a != b),
            "swaps": len(set(a) - set(b)),
            "search_gain": x["search"][ref] - x["search"][i],
            "diag_gain": x["diag"][ref] - x["diag"][i],
            "val_gain": x["val"][ref] - x["val"][i],
            "val_pp": x["acc"][i] - x["acc"][ref],
            "test_pp": u["test_acc"] - v["test_acc"] if u and v else None,
            "test_ce": v["test_ce"] - u["test_ce"] if u and v else None,
            "mac_diff": 100 * (u["mac"] - v["mac"]) / 253155584 if u and v else None,
        }


def analyze(d):
    mat = []
    cases = []
    space = []
    extra = []
    allidx = list(range(58))
    for h, v in d.rows.items():
        m, s, q = h
        broad = [k for k in range(58) if d.names[k] not in keys]
        # All 72 rules are a separate sensitivity check, including dimension recalibration.
        x = d.x[h]
        for tag, pool in [("all", allidx), ("mix", broad)]:
            space.append(
                {
                    "model": m,
                    "seed": s,
                    "q": q,
                    "pool": tag,
                    "unique": d.cost(h, pool),
                    "search_span": np.ptp(x["search"][pool]),
                    "val_span": np.ptp(x["val"][pool]),
                    "distinct_loss": len(set(np.round(x["val"][pool], 6))),
                }
            )
        k = d.pick(h, allidx)
        for target in qs:
            z = (m, s, target)
            l = d.pick(z, allidx)
            y = d.x[z]
            r = d.compare(z, k)
            cases.append(
                dict(
                    model=m,
                    seed=s,
                    source=q,
                    target=target,
                    source_rule=d.names[k],
                    target_rule=d.names[l],
                    direct_match=int(v[k]["rule"] == d.names[l]),
                    plan_match=int(d.rows[z][k]["plan"] == d.rows[z][l]["plan"]),
                    direct_val_gap=y["val"][k] - y["val"][l],
                    **r,
                )
            )
            for tag, pool in [("all", allidx), ("mix", broad)]:
                for field in ["search", "val", "diag"]:
                    a, b = x[field][pool], y[field][pool]

                    def top(w):
                        return set(np.argsort(w, kind="stable")[:5])

                    mat.append(
                        {
                            "model": m,
                            "seed": s,
                            "source": q,
                            "target": target,
                            "pool": tag,
                            "field": field,
                            "rho": rho(a, b),
                            "hit5": len(top(a) & top(b)) / 5
                            if rho(a, b) != None
                            else None,
                        }
                    )
        if q >= 53:
            for t in [10, 11]:
                z = (m, s, t)
                eq = set(d.rows[z][0]["plan"])
                for i in allidx:
                    a = set(d.rows[z][i]["plan"])
                    extra.append(
                        {
                            "model": m,
                            "seed": s,
                            "source": q,
                            "target": t,
                            "rule": d.names[i],
                            "top": (i == k),
                            "changed": int(a != eq),
                            "swaps": len(a - eq),
                            "broad_swaps": len(set(v[i]["plan"]) - set(v[0]["plan"])),
                            "val_gain": d.x[z]["val"][0] - d.x[z]["val"][i],
                        }
                    )
    write("migration", cases)
    write("correlations", mat)
    write("prefix_changes", extra)
    write("spaces", space)
    group(
        "matrix", mat, ["model", "pool", "field", "source", "target"], ["rho", "hit5"]
    )
    group("transfer", cases, ["model", "source", "target"], list(cases[0])[6:])
    group("space", space, ["model", "q", "pool"], list(space[0])[4:])
    if all(
        v["test_pp"] is not None
        for v in cases
        if v["model"] == "P2" or v["target"] <= 11
    ):
        print("all required physical plans present")


if __name__ == "__main__":
    analyze(Data())
