"""Tabulate all selected targets including unavailable states. No interpolation."""

import csv
import json
from statistics import mean

from grid import arms, out, save
from guard import DENSE, authorize

authorize()
table = []
overview = []


def read(name):
    with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


for tag in ["", "tight_", "tight_fine_"]:
    sel = read(tag + "selected")
    paired = read(tag + "paired")
    freedom = read(tag + "freedom")
    targets = json.loads((out / (tag + "targets.json")).read_bytes())
    for k, goal in targets.items():
        f, p = (1 - goal / DENSE) * 100
        meta = {
            "key": k,
            "F": round(f, 6),
            "P": round(p, 6),
            "tol": 0.25 if tag else 0.5,
        }
        rows = []
        for a in arms:
            r = next(t for t in sel if t["key"] == k and t["arm"] == a)
            assert (
                abs(float(r["Fcut"]) - f) <= meta["tol"]
                and abs(float(r["Pcut"]) - p) <= meta["tol"]
            )
            sub = [x for x in freedom if x["key"] == k and x["arm"] == a]
            assert len(sub) == 100
            record = dict(
                **r,
                F=f,
                P=p,
                tol=meta["tol"],
                first=int(r["prefix"]) + 1 if r["events"] != "0" else None,
            )
            for j in ["raw", "viable", "fixed"]:
                record[j] = sum(int(x[j]) for x in sub)
            record["blocked"] = sum(x["viable"] == "0" for x in sub)
            record["stale"] = sum(int(x["stale"]) > 0 for x in sub)
            for t in (70, 80, 90):
                group = [
                    x
                    for x in paired
                    if x["arm"] == a and x["key"] == k and int(x["t"]) == t
                ]
                for mode in ["path", "step", "ten", "finish"]:
                    item = next((x for x in group if x["mode"] == mode), None)
                    for j in ["difference", "delta_pp"]:
                        record[f"{mode}{t}_{j}"] = float(item[j]) if item else None
            rows.append(record)
        table.extend(rows)
        for j in ["minimum", "events", "cumulative", "changes", "blocked"]:
            v = [int(x[j]) for x in rows]
            meta["max_" + j] = max(v)
            meta["sum_" + j] = sum(v)
        for j in ["Fcut", "Pcut"]:
            v = [float(x[j]) for x in rows]
            meta["span_" + j] = max(v) - min(v)
        for t in [70, 80, 90]:
            vals = [
                x[f"path{t}_difference"]
                for x in rows
                if x[f"path{t}_difference"] is not None
            ]
            meta[f"N{t}"] = len(vals)
            meta[f"mean{t}"] = mean(vals) if len(vals) == 5 else None
            meta[f"worst{t}"] = max(vals) if len(vals) == 5 else None
        overview.append(meta)
save("overview", overview)
save("by_method", table)
assert len(overview) == 14 and len(table) == 70
print("key, max edits, total edits, events, abs spreads, worst CE at 70/80")
for x in overview:
    print(
        x["key"],
        x["max_changes"],
        x["sum_changes"],
        x["sum_events"],
        *[
            round(x[j], 4) if x[j] != None else None
            for j in ("span_Fcut", "span_Pcut", "worst70", "worst80")
        ],
    )
