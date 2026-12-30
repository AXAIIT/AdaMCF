"""Read-only endpoint and candidate comparisons at matching checkpoints."""

import json
import sys
from statistics import mean

from grid import out, save
from guard import authorize

authorize()
tag = "tight_" if "--tight" in sys.argv else ""
if "--fine" in sys.argv:
    tag = "tight_fine_"
files = sorted((out / (tag + "frozen/measured")).glob("*.json"))
assert len(files) == 15
pairs = []
checks = []
for f in files:
    r = json.loads(f.read_bytes())
    a = r["arm"]
    t = r["prefix"]
    assert t + 5 == r["epoch"]
    e = r["evals"]
    checks.append(
        {
            "arm": a,
            "t": t,
            "measured": len(e),
            "checked": len(r["checks"]),
            "max_err": max(x["err"] for x in r["checks"]) if r.get("checks") else 0,
        }
    )
    for mode in ("step", "ten", "finish", "path"):
        plans = [x for x in r["plans"] if x["mode"] == mode]
        if not plans:
            continue
        raw = min(plans, key=lambda p, e=e: e[p["raw"]]["search"])
        original = e[raw["raw"]]
        for k in r["targets"]:
            if not plans[0].get(k):
                continue
            pick = min(plans, key=lambda p, k=k, e=e: e[p[k]]["search"])
            current = e[pick[k]]
            pairs.append(
                {
                    "arm": a,
                    "t": t,
                    "key": k,
                    "mode": mode,
                    "raw": len({p["raw"] for p in plans}),
                    "viable": len({p["raw"] for p in plans if p[k] == p["raw"]}),
                    "repaired": len({p[k] for p in plans}),
                    "n": len(current["ids"]),
                    "swaps": len(set(original["ids"]) - set(current["ids"])),
                    "before": raw["j"],
                    "after": pick["j"],
                    "base": e[0]["held"],
                    "raw_ce": original["held"],
                    "ce": current["held"],
                    "difference": current["held"] - original["held"],
                    "delta_pp": (current["correct"] - original["correct"]) / 25,
                    "search_difference": current["search"] - original["search"],
                }
            )
save(tag + "paired", pairs)
save(tag + "checks", checks)
print(
    sum(x["measured"] for x in checks),
    sum(x["checked"] for x in checks),
    max(x["max_err"] for x in checks),
)
for k in sorted({x["key"] for x in pairs}):
    for mode in ("path", "step", "ten", "finish"):
        sample = [
            x for x in pairs if x["mode"] == mode and x["key"] == k and x["t"] == 70
        ]
        print(
            k,
            mode,
            round(mean(x["difference"] for x in sample), 4),
            round(mean(x["delta_pp"] for x in sample), 3),
            *[round(x["difference"], 3) for x in sample],
        )
