"""Post-hoc transition-floor sensitivity, scored from a common prefix at 70."""

import csv
import json
from pathlib import Path

import numpy as np
from guard import (
    TARGET,
    aggregate,
    authorize,
    pool,
    repair,
    resources,
    widths,
    within,
)

authorize()
out = Path("../strict56_results")
root = out / "floors"
root.mkdir(exist_ok=True)
logs = []
with (out / "history.csv").open(encoding="utf-8-sig") as f:
    history = list(csv.DictReader(f))
for file in sorted(out.glob("*_70.json")):
    rec = json.loads(file.read_bytes())
    arm = rec["arm"]
    d = Path(
        "../phase13_seed42/five/full"
        if arm.endswith("5")
        else "../phase11_seed42/full/56",
        arm,
    )
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    tail = rec["plans"][-1]
    rec["plans"] = []
    prefix = set(rec["used"])
    for floor in (0, 8, 16):
        item = {"j": floor, "mode": "suffix", "raw": tail["raw"]}
        for key in TARGET:
            used = prefix.copy()
            avail = pool(tuple(widths(used)[-3:]), key).T
            avail = avail[(avail[:, 1] >= floor) & (avail[:, 3] >= floor * 2)]
            number = len(avail)
            changed = []
            for i in range(70, 100):
                r = ps[i]
                assert max(r["chosen"]) < 1008
                avail = avail[(avail <= aggregate(widths(used))).all(axis=1)]
                assert len(avail) > 0
                with np.load(d / f"scores/{i:03d}.npz") as f:
                    s = np.asarray(r["alpha"], np.float32) @ f["z"]
                plan, swaps = repair(used, s, r["quota"], key, avail, restricted=True)
                if swaps:
                    changed.append(i + 1)
                used.update(plan)
                assert ((avail <= aggregate(widths(used))).all(axis=1)).any()
            if not floor:
                assert used == set().union(
                    *(
                        set(json.loads(r["selected"]))
                        for r in history
                        if r["arm"] == arm and r["budget"] == key
                    )
                )
            item[key] = sorted(used - prefix)
            w = widths(used)
            assert (
                within(w, key)
                and w[9] >= floor
                and w[18] >= floor * 2
                and len(used) == 536
            )
            logs.append(
                {
                    "arm": arm,
                    "budget": key,
                    "floor": floor,
                    "patterns": number,
                    "first": changed[0] if changed else None,
                    "count": len(changed),
                    "difference": len(set(item["raw"]) - used),
                    "stage2": w[9],
                    "stage3": w[18],
                    "min_width": min(w),
                    "flops": resources(w)[0],
                    "params": resources(w)[1],
                }
            )
        rec["plans"].append(item)
    (root / file.name).write_text(json.dumps(rec))
with (out / "floors.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=logs[0])
    writer.writeheader()
    writer.writerows(logs)
