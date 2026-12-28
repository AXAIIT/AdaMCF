"""Paired incremental outcomes for each shared prefix on P2."""

import json

from transfer_analysis import group, out, write


def main():
    p = out / "windows"
    physical = {}
    for f in p.glob("compact_*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            physical[tuple(r["plan"])] = r
    t = json.loads((p / "locked.json").read_text())
    ref = {(v["seed"], v["prefix"], v["q"]): v for v in t if v["source"] == 0}
    results = []
    for r in t:
        b = ref[r["seed"], r["prefix"], r["q"]]
        if r == b:
            continue
        u = physical[tuple(r["plan"])]
        v = physical[tuple(b["plan"])]
        results.append(
            {
                "seed": r["seed"],
                "prefix": r["prefix"],
                "target": r["q"],
                "source": r["source"],
                "rule": r["policy"],
                "swap": len(set(r["plan"]) - set(b["plan"])),
                "changed": int(r["plan"] != b["plan"]),
                "diag": b["diag"] - r["diag"],
                "val": b["val"] - r["val"],
                "test_pp": u["test_acc"] - v["test_acc"],
                "test_ce": v["test_ce"] - u["test_ce"],
                "mac_diff": 100 * (u["mac"] - v["mac"]) / 253155584,
                "win": int(u["test_acc"] > v["test_acc"]),
                "loss": int(u["test_acc"] < v["test_acc"]),
            }
        )
    assert len(results) == 160
    write("window_details", results)
    group("window_by_source", results, ["source"], list(results[0])[5:])
    group("window_by_prefix", results, ["prefix", "source"], list(results[0])[5:])
    print("windows physical", len(physical) - 1)


if __name__ == "__main__":
    main()
