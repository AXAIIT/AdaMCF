"""Run in repeat56_results after phase13/analyze.py --repeat."""

import csv
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

from panels import configs


def read(name):
    with Path(name + ".csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, items):
    with Path(name + ".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


data = {(int(t["seed"]), t["tag"]): t for t in read("results")}
seeds = [0, 1, 2, 42, 123]
assert len(data) == 25
fields = [
    "compact_F",
    "compact_P",
    "flops",
    "params",
    "pre",
    "best",
    "last",
    "tail10",
    "tail50",
    "damage",
    "effective",
    "distinct",
    "decision_s",
    "search_fw",
    "width1",
    "width2",
    "width3",
]
overall = []
contrasts = []
stats = []
for tag in configs:
    rows = [data[s, tag] for s in seeds]
    out = {"tag": tag}
    for k in fields:
        x = [float(t[k]) for t in rows]
        out[k] = mean(x)
        out[k + "_sd"] = stdev(x)
    overall.append(out)
    if tag == "G21":
        continue
    group = []
    for s, t in zip(seeds, rows):
        ref = data[s, "G21"]
        diff = {k: round(float(ref[k]) - float(t[k]), 10) for k in fields}
        group.append(
            dict(tag=tag, seed=s, within=int(abs(float(t["delta_pp"])) <= 0.5), **diff)
        )
    contrasts.extend(group)
    for label, subset in [
        ("all", group),
        ("new", [t for t in group if t["seed"] != 42]),
        ("within", [t for t in group if t["within"]]),
    ]:
        if not subset:
            continue
        for k in fields:
            v = [t[k] for t in subset]
            n = len(v)
            margin = (
                {2: 12.7062, 3: 4.30265, 4: 3.18245, 5: 2.77645}[n]
                * stdev(v)
                / math.sqrt(n)
                if n > 1
                else None
            )
            p = mean(
                abs(sum(a * b for a, b in zip(v, signs))) >= abs(sum(v)) - 1e-10
                for signs in itertools.product((-1, 1), repeat=n)
            )
            stats.append(
                {
                    "tag": tag,
                    "subset": label,
                    "key": k,
                    "n": n,
                    "avg": mean(v),
                    "sd": stdev(v) if n > 1 else None,
                    "low": mean(v) - margin if margin else None,
                    "high": mean(v) + margin if margin else None,
                    "positive": sum(x > 0 for x in v),
                    "ties": v.count(0),
                    "p_signflip": p,
                }
            )
save("paired", contrasts)
save("stats", stats)
save("means", overall)
diagnostics = read("diagnostics")
candidates = read("candidates")
summary = []
for s in seeds:
    name = f"{s}_G21"
    c = [r for r in candidates if r["arm"] == name]
    novel = beats = 0
    for i in range(1, 101):
        plans = c[(i - 1) * 21 : i * 21]
        assert all(int(r["period"]) == i for r in plans)
        chosen = next(t for t in plans if t["selected"] == "1")
        import json

        singles = [t for t in plans if max(json.loads(t["weights"])) == 1]
        assert len(singles) == 3
        novel += chosen["ids"] not in {t["ids"] for t in singles}
        beats += float(chosen["held"]) < min(float(t["held"]) for t in singles)
    for ref in ("single", "C"):
        d = [r for r in diagnostics if r["arm"] == name and r["reference"] == ref]
        assert len(d) == 100
        summary.append(
            {
                "seed": s,
                "reference": ref,
                "novel": novel,
                "beats_all": beats,
                "gap": mean(float(r["gap"]) for r in d),
                "better": sum(float(r["gap"]) < 0 for r in d),
                "changed": sum(r["same"] == "0" for r in d),
            }
        )
save("mechanism", summary)
