"""Lock secondary sensitivity analyses without test labels; reuse physical evaluation."""

import json
from pathlib import Path

import numpy as np
from frozen_policies import keys, load, models, pools, score, seeds
from frozen_three import layers

st = np.repeat([len(g["names"]) > 3 for g in layers], [g["size"] for g in layers])


def cost(plan):
    keep = 1 - np.isin(np.arange(2128), plan).astype(int)
    width = {
        g["names"][0]: sum(keep[g["start"] : g["start"] + g["size"]]) for g in layers
    }
    c = width["bn1.weight"]
    n = 27 * 1024 * c
    for j, o in enumerate(
        [c, width["layer2.0.bn2.weight"], width["layer3.0.bn2.weight"]]
    ):
        side = 1024 // 4**j
        if j:
            n += c * o * side
        for i in range(18):
            n += 9 * (c + o) * width[f"layer{j + 1}.{i}.bn1.weight"] * side
            c = o
    return int(n + 100 * c)


def lock():
    result = []
    target = 253155584
    for label in models:
        t = load(label)
        for q, z in t.items():
            for s, v in z.items():
                if label != "P2" and q not in [213, 426]:
                    continue
                ref = v["equal"]["plan"]
                shared = {i for i in ref if st[i]}
                pool = pools(v)["expanded"]
                admissible = [
                    k
                    for k in pool
                    if {i for i in v[k]["plan"] if st[i]} == shared
                    and abs(cost(v[k]["plan"]) - cost(ref)) <= 0.005 * target
                ]
                train = [i for i in seeds if i != s]
                options = {
                    "matched": min(admissible, key=lambda k: score(v[k])),
                    "matched_fixed": min(
                        admissible,
                        key=lambda k: np.mean([score(z[i][k]) for i in train]),
                    ),
                    "mixture": min(
                        [k for k in pool if k not in keys], key=lambda k: score(v[k])
                    ),
                    "one_for_all": min(
                        pool,
                        key=lambda k: np.mean(
                            [score(t[b][i][k]) for b in t for i in train]
                        ),
                    ),
                }
                for k in keys:
                    if q not in [106, 213, 426]:
                        continue
                    # Removing shared IDs from single-criterion plans: replace them by the lowest eligible ordinary IDs.
                    from frozen_three import groups, normalized, select

                    raw = np.load(f"{label}_{s}.npz")["raw"]
                    u = normalized(raw)[keys.index(k)].copy()
                    u[st] = 10000
                    plan = sorted(select(u, groups, [], q, 1).selected)
                    assert not st[plan].any()
                    v[k + "_ordinary"] = {"plan": plan}
                    options[k + "_ordinary"] = k + "_ordinary"
                for policy, k in options.items():
                    plan = v[k]["plan"]
                    result.append(
                        {
                            "label": label,
                            "budget": q,
                            "seed": s,
                            "policy": policy,
                            "rule": k,
                            "plan": plan,
                            "mac": cost(plan),
                        }
                    )
    Path("secondary.json").write_text(json.dumps(result))
    old = {
        (r["label"], tuple(r["plan"]))
        for r in json.loads(Path("../locked.json").read_text())
    }
    Path("locked.json").write_text(
        json.dumps([r for r in result if (r["label"], tuple(r["plan"])) not in old])
    )


if __name__ == "__main__":
    lock()
