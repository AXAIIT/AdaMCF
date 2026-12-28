"""Lock search-only policies before measuring physically compact models."""

import json
from pathlib import Path

import numpy as np

models = ["P0", "P1", "P2"]
seeds = range(101, 106)
keys = ["L1", "RMS", "Cos", "Fisher", "GW"]


def load(label):
    out = {}
    for seed in seeds:
        rows = [
            json.loads(line)
            for line in Path(f"{label}_{seed}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 361
        for r in rows[1:]:
            out.setdefault(r["budget"], {}).setdefault(seed, {})[r["rule"]] = r
    return out


def score(r, field="search"):
    return float(np.mean(r[field]))


def pools(table):
    local = [n for n in table if n.startswith("local3_")]
    broad = ["equal"] + [n for n in table if n.startswith(("local", "random"))] + keys
    return {
        "local": local,
        "expanded": broad,
        "calibrated": broad + [k for k in table if k not in broad],
    }


def policies(t, s):
    v = t[s]
    p = pools(v)
    assert len(p["expanded"]) == 58 and len(p["calibrated"]) == 72
    res = {
        k: k
        for k in [
            "equal",
            *keys,
            "FG0.25",
            "FG0.5",
            "FG1.0",
            "F0.5",
            "G0.5",
            "omit_L1",
            "omit_RMS",
        ]
    }
    for name, pool in p.items():
        choose = min(pool, key=lambda k: score(v[k]))
        res[name] = choose
        res[name + "_fixed"] = min(
            pool, key=lambda k: np.mean([score(t[o][k]) for o in seeds if o != s])
        )
        if name == "expanded":
            ref = score(v["equal"])
            res["threshold"] = choose if score(v[choose]) < ref * 0.98 else "equal"
            res["best_single_fixed"] = min(
                keys, key=lambda k: np.mean([score(t[o][k]) for o in seeds if o != s])
            )
    return res


def lock():
    rows = []
    for label in models:
        data = load(label)
        for q, t in data.items():
            for s in seeds:
                for policy, k in policies(t, s).items():
                    r = t[s][k]
                    rows.append(
                        {
                            "label": label,
                            "budget": q,
                            "seed": s,
                            "policy": policy,
                            "rule": k,
                            "plan": r["plan"],
                        }
                    )
    Path("locked.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    lock()
