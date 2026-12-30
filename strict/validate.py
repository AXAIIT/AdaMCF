"""Read original score matrices only, write plans and reachability evidence."""

import csv
import json
import time
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from guard import (
    DENSE,
    EDGES,
    TARGET,
    aggregate,
    authorize,
    cost,
    pool,
    possible,
    ranked,
    repair,
    resources,
    widths,
    within,
)

authorize()
out = Path("../strict56_results")
out.mkdir(exist_ok=True)
arms = ["A", "B", "C", "S", "G21", "G66", "A5", "C5", "S5", "D5"]


def write(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def plans_for(arm):
    d = Path(
        "../phase13_seed42/five/full"
        if arm.endswith("5")
        else "../phase11_seed42/full/56",
        arm,
    )
    meta = json.loads((d / "meta.json").read_bytes())
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    weights = meta["weights"]
    used = set()
    states = {k: set() for k in TARGET}
    for i, r in enumerate(ps):
        with np.load(d / f"scores/{i:03d}.npz") as f:
            assert sorted(used) == sorted(f["used"].tolist())
            z = f["z"]
        q = r["quota"]
        orig = set(r["chosen"])
        shared = {t for t in orig if t >= 1008}
        scores = np.asarray(r["alpha"], np.float32) @ z
        assert set(ranked(used | shared, scores)[: q - len(shared)]) | shared == orig
        actual = i in [70, 80, 90]
        boundary = (
            any(
                possible(widths(used), key) and not possible(widths(used | orig), key)
                for key in TARGET
            )
            if i >= 70
            else False
        )
        if actual or boundary:
            # Use the actual frozen prefix, and hold its shared bits common to all candidates.
            proposals = []
            after = 536 - len(used)
            ok = {key: possible(widths(used), key, True) for key in TARGET}
            for j, w in enumerate(weights):
                s = np.asarray(w, np.float32) @ z
                ids = ranked(used, s)
                for mode, num in [("step", q), ("finish", after)]:
                    if not actual and mode == "finish":
                        continue
                    raw = sorted(map(int, ids[:num]))
                    proposal = {"j": j, "mode": mode, "raw": raw}
                    if mode == "step":
                        proposal["native"] = r["sets"][r["map"][j]]["ids"]
                    for key, u in ok.items():
                        if not len(u):
                            proposal[key] = None
                            continue
                        plan, swaps = repair(used, s, num, key, u)
                        assert len(set(raw) - set(plan)) == swaps
                        proposal[key] = plan
                        if mode == "finish":
                            assert within(widths(used | set(plan)), key)
                    proposals.append(proposal)
            # Real historical suffix, with a frozen score tie-break for the fewest changes.
            tail = set().union(*(set(x["chosen"]) for x in ps[i:]))
            assert max(tail) < 1008
            s = scores.copy()
            s[list(tail)] -= 10
            item = {"j": -1, "mode": "suffix", "raw": sorted(tail)}
            for key, u in ok.items():
                item[key] = repair(used, s, after, key, u)[0] if len(u) else None
            if actual:
                proposals.append(item)
            (out / f"{arm}_{i}.json").write_text(
                json.dumps(
                    {
                        "arm": arm,
                        "prefix": i,
                        "boundary": boundary,
                        "epoch": i // 10 * 10 + 5,
                        "used": sorted(used),
                        "plans": proposals,
                        "checkpoint": meta["checkpoint"],
                    }
                )
            )
        used |= orig
        w = widths(used)
        assert w.tolist() == r["widths"] and np.array_equal(
            cost(aggregate(w), w[-3:]), resources(w)
        )
        for key, chosen in states.items():
            chosen.update(shared)
            old = chosen.copy()
            picked, swaps = repair(chosen, scores, q - len(shared), key)
            chosen.update(picked)
            final = widths(chosen)
            assert len(chosen) == len(used) and min(final) > 0 and possible(final, key)
            rawok = possible(w, key)
            if swaps:
                # Independent aggregate exhaustive check over all current deletion allocations.
                X = aggregate(widths(old))
                avail = possible(widths(old), key, True)
                caps = np.unique(np.minimum(X - avail, q), axis=0)
                ids = ranked(old, scores)
                original = set(ids[: q - len(shared)])
                options = [ids[(ids >= a) & (ids < b)] for a, b in pairwise(EDGES)]
                objective = []
                for counts in product(range(q + 1), repeat=4):
                    job = (*counts, q - len(shared) - sum(counts))
                    if job[-1] < 0 or not np.any((caps >= job).all(axis=1)):
                        continue
                    subset = np.concatenate([x[:n] for x, n in zip(options, job)])
                    objective.append(
                        (
                            len(original - set(subset)),
                            scores[subset].sum(dtype=np.float64),
                        )
                    )
                best = min(objective)
                assert (
                    best[0] == swaps
                    and abs(best[1] - scores[list(picked)].sum(dtype=np.float64)) < 1e-8
                )
            history.append(
                {
                    "arm": arm,
                    "budget": key,
                    "period": i + 1,
                    "raw_reachable": int(rawok),
                    "swaps": swaps,
                    "selected": str(sorted(set(picked) | shared)),
                    "delta": len(used - chosen),
                    "flops": resources(final)[0],
                    "params": resources(final)[1],
                    "min_width": min(final),
                }
            )
    for key, chosen in states.items():
        w = widths(chosen)
        assert within(w, key)
        rec = [x for x in history if x["arm"] == arm and x["budget"] == key]
        changes = [x for x in rec if x["swaps"]]
        f, p = (1 - resources(w) / DENSE) * 100
        summaries.append(
            {
                "arm": arm,
                "budget": key,
                "first": next(
                    (x["period"] for x in rec if not x["raw_reachable"]), None
                ),
                "interventions": len(changes),
                "swaps": sum(x["swaps"] for x in changes),
                "final_diff": len(used - chosen),
                "Fcut": f,
                "Pcut": p,
                "counts": str(aggregate(w).tolist()),
                "patterns": pool(tuple(w[-3:]), key).shape[1],
            }
        )


history = []
summaries = []
for name in arms:
    plans_for(name)
    print(name, time.ctime(), flush=True)
write("history", history)
write("structural", summaries)
