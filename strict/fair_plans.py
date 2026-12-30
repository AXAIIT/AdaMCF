"""Predeclare structure-selected targets. No use of diagnostic labels."""

import json
import sys
from pathlib import Path

import numpy as np
from grid import arms, out, save
from guard import TARGET, aggregate, authorize, pool, ranked, repair, widths
from screen import point, replay, source

authorize()
for k, f, p in [
    ("T", 49.25, 56.5),
    ("R", 51.25, 56.25),
    ("M", 50.75, 56.25),
    ("L", 51, 56),
]:
    point(k, f, p)
tag = ""
if "--tight" in sys.argv:
    tag = "tight_"
    for name, fx, px in [
        ("N", 51, 56.25),
        ("M", 50.75, 56.25),
        ("L", 51, 56),
        ("R", 51.25, 56.25),
    ]:
        point(tag + name, fx, px)
if "--fine" in sys.argv:
    tag = "tight_fine_"
    for name, fx, px in [
        ("U", 50.9, 56.25),
        ("V", 50.85, 56.25),
        ("W", 50.65, 56.25),
        ("Y", 50.6, 56.2),
    ]:
        point(tag + name, fx, px)
dest = out / (tag + "plans")
dest.mkdir(exist_ok=True)
freedom = []
summary = []
targets = {k: v.tolist() for k, v in TARGET.items() if k.startswith(tag)}
for a in arms:
    ps, z, sets, weights = source(a)
    paths = {}
    for k in targets:
        r, paths[k] = replay(a, k, 0, freedom)
        summary.append(r)
    for i in [70, 80, 90]:
        used = sets[i]
        rec = json.loads(Path(f"../strict56_results/{a}_{i}.json").read_bytes())
        assert sorted(used) == rec["used"]
        rec.update(targets=targets, plans=[])
        tail = sets[-1] - used
        assert max(tail) < 1008
        path = {"mode": "path", "j": -1, "raw": sorted(tail)}
        for k in targets:
            if used <= paths[k][-1]:
                path[k] = sorted(paths[k][-1] - used)
        rec["plans"].append(path)
        w = widths(used)
        pools = {k: pool(tuple(w[-3:]), k).T for k in targets}
        pools = {k: p[(p <= aggregate(w)).all(axis=1)] for k, p in pools.items()}
        for j, weight in enumerate(weights):
            s = np.array(weight, np.float32) @ z[i]
            ids = ranked(used, s)
            for mode, num in [
                ("step", ps[i]["quota"]),
                ("ten", len(sets[i + 10] - used)),
                ("finish", len(tail)),
            ]:
                if num == len(tail) and mode == "ten":
                    continue
                plan = {"mode": mode, "j": j, "raw": sorted(map(int, ids[:num]))}
                for key, available in pools.items():
                    if len(available):
                        adj, m = repair(used, s, num, key, available, restricted=True)
                        assert len(adj) == num and len(set(plan["raw"]) - set(adj)) == m
                        plan[key] = adj
                rec["plans"].append(plan)
        (dest / f"{a}_{i}.json").write_text(json.dumps(rec))
    print(a, flush=True)
save(tag + "selected", summary)
save(tag + "freedom", freedom)
(out / (tag + "targets.json")).write_text(json.dumps(targets))
