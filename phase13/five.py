"""Q5-A. Freeze the four mixed candidates from Phase 9 before training."""

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def derive(path):
    samples = defaultdict(list)
    with open(path, encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if (r["net"], r["tag"], r["source"]) != ("56", "Q5-A", "Reuse") or r[
                "seed"
            ] not in ("0", "1", "2", "3"):
                continue
            w = tuple(float(r[k]) for k in ["wL", "wR", "w3", "wF", "wG"])
            if min(w) > 0 and max(w) > 0.21:
                samples[w].append(float(r["search"]))
    assert all(len(v) == 16 for v in samples.values())
    return sorted(samples, key=lambda w: mean(samples[w]))[:4]


path = Path(__file__).with_name("locked.json")
if __name__ == "__main__":
    path.write_text(json.dumps(derive(sys.argv[1]), indent=2) + "\n")
else:
    locked = json.loads(path.read_bytes())
    vertices = [[float(j == i) for j in range(5)] for i in range(5)]
    pairs = [
        [0.5 * int(j in ij) for j in range(5)]
        for ij in itertools.combinations(range(5), 2)
    ]
    eq = [0.2] * 5
    c3 = [0, 0, 0.6, 0, 0.4]
    pool = [*vertices, *pairs, eq, c3, *locked]
    assert len(set(map(tuple, pool))) == 21 and all(
        abs(sum(w) - 1) < 1e-6 for w in pool
    )
    banks = {"A5": [eq], "C5": [locked[0]], "S5": vertices, "D5": pool}
    refs = {"A5": eq, "C5": locked[0], "C3": c3, "B": vertices[2]}
