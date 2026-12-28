"""Validate frozen artifacts. Run from output/frozen_three after the summary scripts."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from frozen_policies import load, models, policies, seeds


def read(n):
    with Path(n + ".csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check():
    for name, size in [
        ("candidates", 5400),
        ("policy", 1575),
        ("extra_test", 505),
        ("single_rank", 720),
        ("ordinary_size", 675),
    ]:
        assert len(read(name)) == size, (name, len(read(name)))
    assert (
        sum(float(r["unique"]) for r in read("diversity") if r["pool"] == "calibrated")
        == 2700
    )
    compact = {}
    for p in Path(".").rglob("compact_*.jsonl"):
        for row in p.read_text().splitlines():
            r = json.loads(row)
            key = (r["label"], tuple(r["plan"]))
            if key in compact:
                assert compact[key] == r
            compact[key] = r
    assert len(compact) == 715
    assert all(
        compact[m, ()]["test_acc"] == a for m, a in zip(models, [71.94, 74.32, 77.2])
    )
    lock = json.loads(Path("locked.json").read_text())
    for m in models:
        t = load(m)
        for q, u in t.items():
            for s in seeds:
                v = u[s]
                assert len(v) == 72
                subset = [
                    r for r in lock if (r["label"], r["budget"], r["seed"]) == (m, q, s)
                ]
                assert {r["policy"]: r["rule"] for r in subset} == policies(u, s)
                for r in subset:
                    assert r["plan"] == v[r["rule"]]["plan"]
                    assert len(set(r["plan"])) == q
                    assert (m, tuple(r["plan"])) in compact
    for s in seeds:
        ids = [np.load(f"{m}_{s}.npz")["ids"] for m in models]
        assert np.array_equal(ids[0], ids[1]) and np.array_equal(ids[0], ids[2])
    for r in read("extra_test"):
        x = r["model"], int(r["budget"]), int(r["seed"])
        if r["policy"] == "pooled":
            assert r["rule"] == next(
                v["rule"]
                for v in read("extra_test")
                if v["policy"] == "pooled"
                and v["model"] == x[0]
                and int(v["budget"]) == x[1]
            )
    for target in re.findall(
        r"\]\(([^)]+)\)", Path("report.md").read_text(encoding="utf-8-sig")
    ):
        assert Path(target).is_file()
    print(
        "Verified 5400 candidates, 1575 locked decisions, 505 additional comparisons, 715 physical sets incl. baseline"
    )


if __name__ == "__main__":
    check()
