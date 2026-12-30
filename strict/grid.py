"""Structure-only minimax search, strict experimental sandbox."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from guard import DENSE, TARGET, aggregate, authorize, cost, pool

arms = ["A", "B", "C", "S", "G21"]
out = Path("../fair56")


def save(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def src(a):
    return Path("../phase11_seed42/full/56") / a


def periods(a):
    return list(map(json.loads, (src(a) / "periods.jsonl").read_bytes().splitlines()))


def resources(a):
    p = periods(a)
    return np.array([aggregate(r["widths"]) for r in p], dtype=np.int16), tuple(
        p[-1]["widths"][-3:]
    )


states = {a: resources(a) for a in arms}


def lower(f, p):
    bound = []
    for X, u in states.values():
        actual = (1 - cost(X[-1], u) / DENSE) * 100
        marginal = np.ptp(cost(np.eye(5, dtype=int), u), axis=0) * 100 / DENSE
        bound.append(
            max(
                0,
                int(np.ceil(((np.abs(actual - [f, p]) - 0.5) / marginal).max() - 1e-9)),
            )
        )
    return max(bound)


def evaluate(point):
    f, p = point
    key = str(point)
    TARGET[key] = DENSE * (1 - np.array(point) / 100)
    row = {"F": f, "P": p, "lower": lower(f, p)}
    for arm, (X, u) in states.items():
        a = pool(u, key)
        if not a.size:
            return None
        m = np.maximum(a - X[-1, :, None], 0).sum(axis=0)
        row[arm] = int(m.min())
        ok = (a[1] >= 16) & (a[3] >= 32)
        if not ok.any():
            return None
        row[arm + "protected"] = int(m[ok].min())
        # Last prefix with a non-bottleneck solution
        lo, hi = 0, 101
        b = np.ascontiguousarray(a[:, ok])
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ((b <= X[mid - 1, :, None]).all(axis=0)).any():
                lo = mid
            else:
                hi = mid
        row[arm + "prefix"] = lo
    row.update(
        worst=max(row[a] for a in arms),
        avg=sum(row[a] for a in arms) / 5,
        worst16=max(row[a + "protected"] for a in arms),
        avg16=sum(row[a + "protected"] for a in arms) / 5,
        prefix16=min(row[a + "prefix"] for a in arms),
    )
    return row


if __name__ == "__main__":
    authorize()
    out.mkdir(exist_ok=True)
    grid = [(i / 4, j / 4) for i in range(172, 221) for j in range(208, 245)]
    selected = [pt for pt in grid if lower(*pt) <= 44]
    print(len(grid), len(selected), flush=True)
    with ProcessPoolExecutor(5) as ex:
        allrows = list(ex.map(evaluate, selected, chunksize=3))
    rows = [r for r in allrows if r]
    assert len(rows) == len(selected)
    save("grid", rows)
    save("bounds", [{"F": f, "P": p, "lower": lower(f, p)} for f, p in grid])
    for keys in (
        ["worst", "avg", "worst16"],
        ["worst16", "avg16", "avg"],
        ["worst16", "avg", "avg16"],
    ):
        best = min(rows, key=lambda r: tuple(r[k] for k in keys))
        print(best, flush=True)
