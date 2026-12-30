"""Audit paired frozen evaluations. Positive gap means the constraint increased CE."""

import csv
import json
from pathlib import Path
from statistics import mean

from guard import authorize, widths, within

authorize()
out = Path("../strict56_results")
files = sorted((out / "frozen/measured").glob("*.json"))
assert len(files) == 46
with (out / "structural.csv").open(encoding="utf-8-sig") as f:
    struct = {(x["arm"], x["budget"]): x for x in csv.DictReader(f)}


def save(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


pairs = []
cand = []
errors = []
n = 0
for file in files:
    r = json.loads(file.read_bytes())
    arm = r["arm"]
    i = r["prefix"]
    e = r["evals"]
    n += len(e)
    errors.extend(x["err"] for x in r["checks"])
    assert e[0]["ids"] == []
    for mode in ["step", "finish", "suffix"]:
        p = [x for x in r["plans"] if x["mode"] == mode]
        if not p:
            continue

        def winner(key, p=p, e=e):
            return min(p, key=lambda v: e[v[key]]["search"])

        raw = winner("raw")
        old = e[raw["raw"]]
        for key in ["G", "P"]:
            if p[0][key] is None:
                continue
            pick = winner(key)
            current = e[pick[key]]
            samew = e[raw[key]]
            native = e[winner("native")["native"]] if mode == "step" else old
            for plan in p:
                a, b = e[plan["raw"]], e[plan[key]]
                if mode != "step":
                    assert within(widths(set(r["used"] + b["ids"])), key)
                cand.append(
                    {
                        "arm": arm,
                        "prefix": i,
                        "mode": mode,
                        "budget": key,
                        "j": plan["j"],
                        "old": plan["raw"],
                        "new": plan[key],
                        "swaps": len(set(a["ids"]) - set(b["ids"])),
                        "gap": b["held"] - a["held"],
                        "search": b["search"],
                        "held": b["held"],
                        "top1": b["correct"] / 25,
                    }
                )
            pairs.append(
                {
                    "arm": arm,
                    "prefix": i,
                    "period": i + 1,
                    "snapshot": r["epoch"] - 5,
                    "actual": int(i % 10 == 0),
                    "boundary": int(str(i + 1) == struct[arm, key]["first"]),
                    "mode": mode,
                    "budget": key,
                    "raw": len({x["raw"] for x in p}),
                    "viable": len({x["raw"] for x in p if x["raw"] == x[key]}),
                    "repaired": len({x[key] for x in p}),
                    "winner": raw["j"],
                    "new": pick["j"],
                    "changed": int(raw["j"] != pick["j"]),
                    "repair": len(set(old["ids"]) - set(samew["ids"])),
                    "swaps": len(set(old["ids"]) - set(current["ids"])),
                    "baseline": e[0]["held"],
                    "raw_damage": old["held"] - e[0]["held"],
                    "damage": current["held"] - e[0]["held"],
                    "gap": current["held"] - old["held"],
                    "same_weight": samew["held"] - old["held"],
                    "native_gap": current["held"] - native["held"],
                    "accuracy_pp": (current["correct"] - old["correct"]) / 25,
                    "search_gap": current["search"] - old["search"],
                }
            )
save("paired", pairs)
save("evaluated", cand)
print(len(pairs), len(cand), n, len(errors), max(errors))
for mode in ("step", "finish", "suffix", "boundary"):
    for key in ("G", "P"):
        a = [
            x
            for x in pairs
            if x["budget"] == key
            and (
                x["mode"] == mode and x["actual"]
                if mode != "boundary"
                else x["boundary"] and x["mode"] == "step"
            )
        ]
        print(
            mode,
            key,
            len(a),
            *[
                round(mean(r[j] for r in a), 6)
                for j in ["raw_damage", "damage", "gap", "accuracy_pp"]
            ],
            *[sum(r[j] for r in a) for j in ["raw", "viable", "repaired", "changed"]],
        )
