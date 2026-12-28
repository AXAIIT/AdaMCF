"""Review P2 compression versus fixed rules, exact candidate costs and size-72 sensitivity."""

import csv
import itertools
import json

import numpy as np
from transfer_analysis import (
    Data,
    group,
    large,
    load,
    models,
    out,
    qs,
    rho,
    seeds,
    write,
)
from transfer_pools import greedy


def main():
    d = Data()
    timing = []
    for f in sorted(out.glob("timing_*.jsonl")):
        timing += list(map(json.loads, f.read_text().splitlines()))
    assert len(timing) == 120
    write("timing", timing)
    group("timing_avg", timing, ["q", "size"], ["unique", "seconds"])
    sens = []
    for m in models:
        data = load(m)
        for s in seeds:
            names = list(data[11][s])
            assert len(names) == 72
            for a, b in itertools.combinations(data, 2):
                for field in ["search", "diag", "val"]:
                    x, y = [
                        np.array([np.mean(data[q][s][k][field]) for k in names])
                        for q in (a, b)
                    ]
                    sens.append(
                        {
                            "model": m,
                            "seed": s,
                            "source": a,
                            "target": b,
                            "field": field,
                            "rho": rho(x, y),
                        }
                    )
    group("sensitivity72", sens, ["model", "source", "target", "field"], ["rho"])
    rows = []
    for s in seeds:
        train = [h for h in d.rows if h[1] != s and h[2] in large]
        for weighted in (False, True):
            ix = greedy(d, train, weighted)
            for q in qs:
                h = ("P2", s, q)
                for n in [8, 12, 16, 58]:
                    pool = ix[:n] if n != 58 else range(58)
                    a = d.pick(h, pool)
                    b = min(
                        sorted(pool),
                        key=lambda i: np.mean(
                            [d.x["P2", o, q]["search"][i] for o in seeds if s != o]
                        ),
                    )
                    y = d.compare(h, a, b)
                    rows.append(
                        dict(
                            model="P2",
                            seed=s,
                            q=q,
                            size=n,
                            weighted=weighted,
                            chosen=d.names[a],
                            fixed=d.names[b],
                            **y,
                        )
                    )
    write("compressed_fixed", rows)
    group("fixed_check", rows, ["q", "size", "weighted"], list(rows[0])[7:])
    for name in ["migration", "pool_cases", "refit"]:
        with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
            assert all(v["test_pp"] != "" for v in csv.DictReader(f))
    for m in models:
        for s in seeds:
            assert all(
                abs(d.x[m, s, k]["val"][0] - np.mean(d.rows[m, s, k][0]["val"])) < 1e-9
                for k in qs
            )
            if m == "P2":
                for k in [10, 11]:
                    h = (m, s, k)
                    assert d.cost(h, range(53)) == 1
                    for a in large:
                        assert d.compare(h, d.pick((m, s, a), range(58)))["swaps"] == 0
    print("All transfer, fold and refit test plans covered.")


if __name__ == "__main__":
    main()
