"""Compare path-level repairs on exactly the same archived prefix."""

import csv
import json
from pathlib import Path

import numpy as np
from guard import TARGET, authorize, possible, ranked, repair, widths, within

authorize()
out = Path("../strict56_results")
root = out / "cumulative"
root.mkdir(exist_ok=True)


def read(k):
    with (out / (k + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


hist = read("history")
freedom = []
for arm in dict.fromkeys(r["arm"] for r in hist):
    d = Path(
        "../phase13_seed42/five/full"
        if arm.endswith("5")
        else "../phase11_seed42/full/56",
        arm,
    )
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    weights = json.loads((d / "meta.json").read_bytes())["weights"]
    paths = {}
    for key in TARGET:
        rows = [r for r in hist if r["arm"] == arm and r["budget"] == key]
        used = set()
        for i, (r, h) in enumerate(zip(ps, rows)):
            shared = {j for j in r["chosen"] if j >= 1008}
            used |= shared
            q = r["quota"] - len(shared)
            with np.load(d / f"scores/{i:03d}.npz") as f:
                z = f["z"]
                old = set(f["used"].astype(int))
            raw = set()
            fixed = set()
            viable = set()
            available = None
            for j, w in enumerate(weights):
                s = np.asarray(w, np.float32) @ z
                ids = ranked(used, s)
                proposal = tuple(sorted(map(int, ids[:q])))
                raw.add(proposal)
                if possible(widths(used | set(proposal)), key):
                    viable.add(proposal)
                    corrected = proposal
                else:
                    if available is None:
                        available = possible(widths(used), key, True)
                    corrected = repair(used, s, q, key, available)[0]
                fixed.add(corrected)
                if j == r["winner"]:
                    assert set(corrected) | shared == set(json.loads(h["selected"]))
            freedom.append(
                {
                    "arm": arm,
                    "budget": key,
                    "period": i + 1,
                    "raw": len(raw),
                    "viable": len(viable),
                    "corrected": len(fixed),
                    "stale": len(old - used),
                    "active": int(h["swaps"]) > 0,
                }
            )
            used.update(json.loads(h["selected"]))
        paths[key] = used
        assert len(used) == 536 and within(widths(used), key)
    for prefix in (70, 80, 90):
        rec = json.loads((out / f"{arm}_{prefix}.json").read_bytes())
        tail = rec["plans"][-1]
        assert tail["mode"] == "suffix"
        item = {"j": -2, "mode": "suffix", "raw": tail["raw"]}
        for k in TARGET:
            if set(rec["used"]) <= paths[k]:
                item[k] = sorted(paths[k] - set(rec["used"]))
            else:
                item[k] = None
        rec["plans"] = [item]
        (root / f"{arm}_{prefix}.json").write_text(json.dumps(rec))
    print(arm, flush=True)
with (out / "freedom.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=freedom[0])
    w.writeheader()
    w.writerows(freedom)
