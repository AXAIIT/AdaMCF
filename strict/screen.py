"""Compare a fixed historical score replay across structurally screened budgets."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from grid import arms, out, periods, save, src, states
from guard import (
    DENSE,
    TARGET,
    aggregate,
    authorize,
    pool,
    ranked,
    repair,
    resources,
    widths,
    within,
)


@lru_cache(None)
def source(a):
    ps = periods(a)
    z = []
    sets = [set()]
    for i, r in enumerate(ps):
        with np.load(src(a) / f"scores/{i:03d}.npz") as f:
            assert set(f["used"]) == sets[-1]
            z.append(f["z"])
        sets.append(sets[-1] | set(r["chosen"]))
    return ps, z, sets, json.loads((src(a) / "meta.json").read_bytes())["weights"]


def point(key, f, p):
    if key not in TARGET:
        TARGET[key] = DENSE * (1 - np.array([f, p]) / 100)


def replay(a, key, floor, detail=None):
    ps, z, sets, _bank = source(a)
    X, u = states[a]
    pat = pool(u, key)
    if floor:
        pat = np.ascontiguousarray(pat[:, (pat[1] >= floor) & (pat[3] >= 2 * floor)])
    minimum = int(np.maximum(pat - X[-1, :, None], 0).sum(axis=0).min())
    lo, hi = 24, 101
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if np.any((pat <= X[mid - 1, :, None]).all(axis=0)):
            lo = mid
        else:
            hi = mid
    assert (pat <= X[lo - 1, :, None]).all(axis=0).any()
    prefix = lo
    chosen = sets[lo].copy()
    events = total = 0
    masks = [s.copy() for s in sets[: lo + 1]]
    avail = pat[:, (pat <= X[lo - 1, :, None]).all(axis=0)].T
    for i in range(lo, 100):
        r = ps[i]
        s = np.array(r["alpha"], np.float32) @ z[i]
        ids, m = repair(chosen, s, r["quota"], key, avail, restricted=True)
        events += int(m > 0)
        total += m
        chosen.update(ids)
        masks.append(chosen.copy())
        w = widths(chosen)
        avail = avail[(avail <= aggregate(w)).all(axis=1)]
        assert len(avail) and min(w) > 0 and len(chosen) == len(sets[i + 1])
    w = widths(chosen)
    assert (
        len(chosen) == 536 and within(w, key) and w[9] >= floor and w[18] >= 2 * floor
    )
    if detail is not None:
        freedom(a, key, floor, masks, pat, detail)
    fc, pc = (1 - resources(w) / DENSE) * 100
    return {
        "key": key,
        "floor": floor,
        "arm": a,
        "minimum": minimum,
        "prefix": prefix,
        "events": events,
        "cumulative": total,
        "changes": len(sets[-1] - chosen),
        "stage2": int(w[9]),
        "stage3": int(w[18]),
        "Fcut": fc,
        "Pcut": pc,
        "lowest": min(w),
    }, masks


def freedom(a, key, floor, masks, pat, detail):
    ps, z, sets, bank = source(a)
    for i in range(100):
        r = ps[i]
        shared = {j for j in r["chosen"] if j >= 1008}
        used = masks[i] | shared
        q = r["quota"] - len(shared)
        trial = pat if i >= 24 or a != "S" else pool((16, 32, 64), key)
        if floor and i < 24 and a == "S":
            trial = trial[:, (trial[1] >= floor) & (trial[3] >= 2 * floor)]
        avail = None
        raw = set()
        viable = set()
        fixed = set()
        for j, weight in enumerate(bank):
            s = np.array(weight, np.float32) @ z[i]
            orig = tuple(sorted(map(int, ranked(used, s)[:q])))
            raw.add(orig)
            rem = aggregate(widths(used | set(orig)))
            if (trial[:, ::501] <= rem[:, None]).all(axis=0).any() or (
                trial <= rem[:, None]
            ).all(axis=0).any():
                viable.add(orig)
                result = orig
            else:
                if avail is None:
                    avail = trial[
                        :, (trial <= aggregate(widths(used))[:, None]).all(axis=0)
                    ].T
                result = repair(used, s, q, key, avail, restricted=True)[0]
            fixed.add(result)
            if j == r["winner"]:
                assert used | set(result) == masks[i + 1]
        detail.append(
            {
                "key": key,
                "arm": a,
                "period": i + 1,
                "raw": len(raw),
                "viable": len(viable),
                "fixed": len(fixed),
                "stale": len(sets[i] - masks[i]),
            }
        )


def run(pt):
    f, p = pt[:2]
    key = ("tight_" if len(pt) > 2 else "") + f"{f:g}_{p:g}"
    point(key, f, p)
    data = []
    for floor in [0] if len(pt) > 2 else [0, 16]:
        for a in arms:
            r, _ = replay(a, key, floor)
            data.append(dict(F=f, P=p, **r))
    return data


def score(rows):
    # Smallest worst deviation, then fewest worst interventions, then mean.
    return (
        max(int(r["changes"]) for r in rows),
        max(int(r["events"]) for r in rows),
        sum(int(r["changes"]) for r in rows),
    )


if __name__ == "__main__":
    authorize()
    with (out / "grid.csv").open(encoding="utf-8-sig") as file:
        pts = [(float(r["F"]), float(r["P"])) for r in csv.DictReader(file)]
    with ProcessPoolExecutor(5) as ex:
        table = [r for batch in ex.map(run, pts) for r in batch]
    save("screen", table)
    for floor in [0, 16]:
        groups = [
            [r for r in table if r["floor"] == floor and (r["F"], r["P"]) == p]
            for p in pts
        ]
        for rr in sorted(groups, key=score)[:5]:
            print(
                floor,
                rr[0]["key"],
                score(rr),
                [(x["changes"], x["stage2"], x["stage3"]) for x in rr],
            )
