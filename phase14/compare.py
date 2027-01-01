"""Run after phase13/analyze.py --natural in natural56_results."""

import csv
import json
from pathlib import Path
from statistics import mean


def read(name):
    return list(csv.DictReader(Path(name + ".csv").open(encoding="utf-8-sig")))


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(p):
    return json.loads(p.read_bytes())


r = read("results")
ref = next(x for x in r if x["arm"] == "G21")
metric = ref.get("metric", "flops")
target = int(ref["compact_P" if metric == "params" else "compact_F"])
sweep = []
for batch in ["first", "second", "extra"]:
    path = Path(batch)
    if not (path / "assignments.json").exists():
        continue
    jobs = load(path / "assignments.json")
    if "S" not in jobs:
        continue
    winner = jobs["S"]
    values = {}
    for d in [path / "full/S", *sorted((path / "calibration").glob("*"))]:
        cfg = load(d / "meta.json")["config"]
        n = cfg["total"]
        ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
        assert len(ps) == 100 and all(t["verified"] for t in ps)
        assert sum(t["quota"] for t in ps) == n
        th = load(d / "thop.json")
        values[n] = th["compact"][metric]
        gap = th[metric + "_cut"] - float(ref[metric])
        sweep.append(
            {
                "batch": batch,
                "groups": n,
                "rate": cfg["group_rate"],
                "Fcut": th["flops_cut"],
                "gap": gap,
                "within": abs(gap) <= 0.5,
                "Pcut": th["params_cut"],
                "ft": n == winner,
            }
        )
    assert winner == min(values, key=lambda n: (abs(values[n] - target), n))
save("S_calibration", sweep)
contrasts = []
for arm in "ABCS":
    row = min(
        (x for x in r if x["arm"].startswith(arm + "-")),
        key=lambda x: abs(float(x["delta_pp"])),
    )
    contrasts.append(
        dict(
            arm=row["arm"],
            within=abs(float(row["delta_pp"])) <= 0.5,
            **{
                key: round(float(ref[key]) - float(row[key]), 6)
                for key in [
                    "flops",
                    "params",
                    "compact_P",
                    "compact_F",
                    "pre",
                    "best",
                    "last",
                    "tail10",
                    "tail50",
                    "damage",
                    "decision_s",
                ]
            },
        )
    )
save("G21_minus_controls", contrasts)
c = [i for i in read("candidates") if i["arm"] == "G21"]
exclusive = []
for i in range(1, 101):
    plans = [t for t in c if int(t["period"]) == i]
    chosen = next(t for t in plans if int(t["selected"]))
    singles = [t for t in plans if max(json.loads(t["weights"])) == 1]
    assert len(singles) == 3
    single = min(singles, key=lambda t: float(t["search"]))
    exclusive.append(
        {
            "period": i,
            "novel": chosen["ids"] not in {t["ids"] for t in singles},
            "gap": float(chosen["held"]) - float(single["held"]),
            "beats_all": float(chosen["held"]) < min(float(t["held"]) for t in singles),
        }
    )
save("fusion_structures", exclusive)
new = [t for t in exclusive if t["novel"]]
print(
    len(new),
    mean(t["gap"] for t in new),
    sum(t["beats_all"] for t in new),
    sum(t["gap"] < 0 for t in new),
)
