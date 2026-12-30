"""Summarize the end-mask stress tests. CE and accuracy relative to original tail."""

import csv
import json
from pathlib import Path
from statistics import mean, median

from guard import authorize

authorize()
out = Path("../strict56_results")


def read(key):
    with (out / (key + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(k, records):
    with (out / (k + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


results = []
checks = []
floors = {(r["arm"], r["budget"], int(r["floor"])): r for r in read("floors")}
for folder in ["frozen", "pathcheck", "floorcheck"]:
    files = sorted((out / folder / "measured").glob("*.json"))
    assert (out / folder / "status").read_text() == "PASSED"
    for f in files:
        rec = json.loads(f.read_bytes())
        e = rec["evals"]
        checks.append(
            {
                "source": folder,
                "state": f.stem,
                "seconds": rec["seconds"],
                "forwards": len(e),
                "checks": len(rec["checks"]),
                "max_error": max([0] + [c["err"] for c in rec["checks"]]),
            }
        )
        if folder == "frozen":
            continue
        for p in rec["plans"]:
            for k in ("G", "P"):
                if p[k] is None:
                    continue
                orig = e[p["raw"]]
                test = e[p[k]]
                level = max(p["j"], 0)
                extra = floors[rec["arm"], k, level]
                assert test["cost"] == [int(extra["flops"]), int(extra["params"])]
                if folder == "floorcheck" and not level:
                    prev = next(
                        x
                        for x in results
                        if x["arm"] == rec["arm"]
                        and x["budget"] == k
                        and x["prefix"] == 70
                    )
                    assert abs(prev["gap"] - (test["held"] - orig["held"])) < 1e-6
                    continue
                results.append(
                    {
                        **extra,
                        "prefix": rec["prefix"],
                        "base": e[0]["held"],
                        "raw": orig["held"],
                        "held": test["held"],
                        "gap": test["held"] - orig["held"],
                        "acc_pp": (test["correct"] - orig["correct"]) / 25,
                    }
                )
save("endpoints", results)
save("checks", checks)
print(
    len(results),
    sum(x["forwards"] for x in checks),
    sum(x["checks"] for x in checks),
    max(x["max_error"] for x in checks),
)
for k in "GP":
    for i in [70, 80, 90]:
        for j in [0, 8, 16] if i == 70 else [0]:
            r = [
                x
                for x in results
                if x["prefix"] == i and x["budget"] == k and int(x["floor"]) == j
            ]
            print(
                k,
                i,
                j,
                len(r),
                round(mean(x["gap"] for x in r), 5),
                round(median(x["gap"] for x in r), 5),
                round(mean(x["acc_pp"] for x in r), 4),
                sum(x["gap"] > 1e-6 for x in r),
            )
    for a in sorted({x["arm"] for x in results}):
        r = [
            x
            for x in results
            if x["prefix"] == 70 and x["arm"] == a and x["budget"] == k
        ]
        print(
            a, *[(x["first"], x["stage3"], round(x["gap"], 3), x["acc_pp"]) for x in r]
        )
