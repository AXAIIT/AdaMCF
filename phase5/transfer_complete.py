"""Build a list of additional P0/P1 plans for transfer and reduced pools."""

import csv
import json

from transfer_analysis import Data, out


def read(n):
    with (out / (n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    d = Data()
    plans = {}
    for name in ["migration", "pool_cases", "refit"]:
        for r in read(name):
            m = r["model"]
            s = int(r["seed"])
            q = int(r.get("target", r.get("q")))
            key = r.get("source_rule", r.get("rule"))
            idx = d.names.index(key)
            plan = tuple(d.rows[m, s, q][idx]["plan"])
            if (m, plan) not in d.tests:
                plans[m, plan] = {"label": m, "policy": name, "plan": plan}
    path = out / "additional"
    path.mkdir(exist_ok=True)
    if plans:
        with (path / "locked.json").open("x", encoding="utf8") as f:
            json.dump(list(plans.values()), f)
    print(len(plans))


if __name__ == "__main__":
    main()
