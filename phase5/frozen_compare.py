"""Validate secondary one-shot comparisons, including ordinary-only single criteria."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np


def read(f):
    with open(f + ".csv", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save(f, t):
    with open(f + ".csv", "w", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=t[0])
        w.writeheader()
        w.writerows(t)


physical = {}
for f in Path(".").rglob("compact_*.jsonl"):
    for l in f.read_text().splitlines():
        v = json.loads(l)
        key = v["label"], tuple(v["plan"])
        if key in physical:
            assert physical[key] == v
        physical[key] = v
main = {
    (r["model"], int(r["budget"]), int(r["seed"]), r["policy"]): r
    for r in read("policy")
}
extra = []
for r in json.loads(Path("secondary/secondary.json").read_text()) + json.loads(
    Path("pooled/pooled.json").read_text()
):
    m, q, s, k = r["label"], r["budget"], r["seed"], r["policy"]
    v = physical[m, tuple(r["plan"])]
    if "mac" in r:
        assert r["mac"] == v["mac"]
    eq = main[m, q, s, "equal"]
    if k.startswith("matched"):
        assert abs(100 * (1 - v["mac"] / 253155584) - float(eq["mac_drop"])) <= 0.500001
    extra.append(
        {
            "model": m,
            "budget": q,
            "seed": s,
            "policy": k,
            "rule": r["rule"],
            "acc": v["test_acc"],
            "ce": v["test_ce"],
            "mac_drop": 100 * (1 - v["mac"] / 253155584),
            "gain": v["test_acc"] - float(eq["test_acc"]),
            "ce_gain": float(eq["test_ce"]) - v["test_ce"],
        }
    )
save("extra_test", extra)
summary = []
for key, v in itertools.groupby(
    sorted(extra, key=lambda r: (r["model"], r["budget"], r["policy"])),
    key=lambda r: (r["model"], r["budget"], r["policy"]),
):
    t = list(v)
    assert len(t) == 5
    summary.append(
        dict(
            model=key[0],
            budget=key[1],
            policy=key[2],
            **{
                k: np.mean([r[k] for r in t])
                for k in ["acc", "ce", "mac_drop", "gain", "ce_gain"]
            },
            wins=sum(r["gain"] > 0 for r in t),
        )
    )
save("extra_summary", summary)
print(len(extra), len(physical))
