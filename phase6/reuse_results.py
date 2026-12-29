"""Run in the unpacked phase8 directory using the locked phase6 bank."""

import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

p = json.loads(Path(__file__).with_name("pools.json").read_bytes())
names = p["pools"]["F"]
omit = {
    "Q5": [],
    "noL1": [0],
    "noRMS": [1],
    "noF": [3],
    "noG": [4],
    "RAG": [0, 3],
    "RAF": [0, 4],
    "AG": [0, 1, 3],
    "RA": [0, 3, 4],
    "LAG": [1, 3],
    "LAF": [1, 4],
    "LRA": [3, 4],
    "AFG": [0, 1],
    "LA": [1, 3, 4],
    "AF": [0, 1, 4],
    "A": [0, 1, 3, 4],
}
sources = ["A500", "A128", "A32", "Aug", "Reuse", "Cos", "Red", "Taylor"]


def save(k, data):
    with open(k + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def rank(x):
    _, i, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - n / 2)[i]


def rho(x, y):
    return np.corrcoef(rank(x), rank(y))[0, 1]


B12 = [
    "equal",
    "random1",
    "Fisher",
    "GW",
    "random20",
    "random10",
    "random6",
    "random21",
    "random24",
    "random28",
    "random7",
    "random27",
]
M5 = ["random1", "random21", "random10", "random15", "random20"]
pools = {
    "mix33": [names[0], *names[21:53]],
    "M5": M5,
    "equal": ["equal"],
    "C": ["random1"],
    "all": names,
    "S": names[53:],
    "B12": B12,
    "full58": names,
}
audit = []
candidates = []
selected = []
pairs = []
ranks = []
by_weight = []
for path in sorted(Path.cwd().glob("1??_??")):
    r = json.loads((path / "data.json").read_bytes())
    a = np.load(path / "scores.npz")
    head = {"seed": r["seed"], "period": r["period"] + 1}
    assert (
        r["replay"] == 58
        and len(set(a["ids"])) == 1500
        and not set(a["ids"][500:]) & set(a["replay_ids"])
    )
    mask = np.ones(2128, bool)
    mask[a["used"]] = False
    z = r["results"]
    lookup = r["plans"]
    assert set(lookup.values()) == set(range(len(z)))
    M = np.array([x["metrics"] for x in z])
    assert M.shape == (len(z), 2, 8) and np.isfinite(M).all()
    baseline = np.array(r["baseline"]).reshape(2, 2, 4).mean(2)
    search, held = M[:, 0, :4].mean(1), M[:, 0, 4:].mean(1)
    acc = M[:, 1, 4:].mean(1)
    sets = [set(x["ids"]) for x in z]
    assert all(len(u) == r["quota"] and mask[list(u)].all() for u in sets)
    shared = {
        j
        for g in r["layers"]
        if len(g["names"]) > 3
        for j in range(g["start"], g["start"] + g["size"])
    }
    audit.append(
        dict(
            **head,
            checkpoint=r["checkpoint"],
            replay=r["replay"],
            plans=len(lookup),
            distinct=len(z),
            cache=sum(x["cached"] for x in z),
            base_ce=baseline[0, 1],
            base_top1=baseline[1, 1],
            seconds=r["seconds"],
        )
    )
    choices = {}
    active = {}
    for source in sources:
        for tag, drop in omit.items():
            if source not in ["A500", "A128", "A32", "Reuse"] and tag != "Q5":
                continue
            key = source + "/" + tag
            rules = {}
            for name in names:
                if tag != "Q5" and name in names[1:21]:
                    continue
                w = np.array(p["bank"][name], np.float32)
                w[drop] = 0
                if w.sum() == 0:
                    continue
                w /= w.sum()
                j = lookup[key + "/" + name]
                rules[name] = j
                candidates.append(
                    dict(
                        **head,
                        source=source,
                        tag=tag,
                        template=name,
                        score3=source,
                        wL1=w[0],
                        wRMS=w[1],
                        w3=w[2],
                        wF=w[3],
                        wGW=w[4],
                        structure=j,
                        ids=" ".join(map(str, sorted(sets[j]))),
                        search=search[j],
                        held=held[j],
                        damage=held[j] - baseline[0, 1],
                        held_acc=acc[j],
                        **{f"ce{i + 1}": x for i, x in enumerate(M[j, 0])},
                        **{f"acc{i + 1}": x for i, x in enumerate(M[j, 1])},
                    )
                )
            for pool, b in pools.items():
                if pool == "full58" and tag != "Q5":
                    continue
                opts = [
                    k
                    for k in names
                    if k in rules
                    and k in b
                    and (pool == "full58" or k not in names[1:21])
                ]
                j0 = int(np.argmin([search[rules[k]] for k in opts]))
                k = opts[j0]
                j = rules[k]
                choices[key, pool] = j
                selected.append(
                    dict(
                        **head,
                        source=source,
                        tag=tag,
                        pool=pool,
                        n=len(opts),
                        unique=len({rules[u] for u in opts}),
                        winner=k,
                        structure=j,
                        search=search[j],
                        held=held[j],
                        damage=held[j] - baseline[0, 1],
                        drop=baseline[1, 1] - acc[j],
                        oracle=min(held[rules[u]] for u in opts),
                        shared=len(shared & sets[j]),
                    )
                )
            active[key] = rules["Cos"]
    contrasts = [
        (u + "/" + tag, u + "/Q5")
        for u in ["A500", "A128", "A32", "Reuse"]
        for tag in omit
        if tag != "Q5"
    ]
    contrasts += [
        (u + "/" + tag, "A500/" + tag) for u in ["A128", "A32", "Reuse"] for tag in omit
    ]
    contrasts += [
        (u + "/Q5", v + "/Q5")
        for u, v in [
            ("Aug", "A128"),
            ("Reuse", "Aug"),
            ("Red", "Cos"),
            ("Taylor", "Cos"),
            ("A128", "Taylor"),
            ("A128", "Red"),
            ("A500", "Cos"),
            ("Reuse", "Cos"),
            ("A128", "Cos"),
        ]
    ]
    contrasts += [
        (u + "/" + tag, u + "/noL1")
        for u in ["A500", "Reuse"]
        for tag in ["RAG", "RAF", "AG", "RA"]
    ]
    contrasts += [
        (u + "/" + tag, u + "/noRMS")
        for u in ["A500", "A128", "A32", "Reuse"]
        for tag in ["LAG", "LAF", "LA", "AFG", "A"]
    ]
    for left, right in contrasts:
        for pool in pools:
            if (left, pool) not in choices:
                continue
            j, k = choices[left, pool], choices[right, pool]
            pairs.append(
                dict(
                    **head,
                    pool=pool,
                    left=left,
                    right=right,
                    search=search[j] - search[k],
                    held=held[j] - held[k],
                    acc=acc[j] - acc[k],
                    swaps=len(sets[j] - sets[k]),
                )
            )
        for name in pools["mix33"]:
            j, k = lookup[left + "/" + name], lookup[right + "/" + name]
            by_weight.append(
                dict(**head, left=left, right=right, rule=name, delta=held[j] - held[k])
            )
    for u in sources:
        j, k = active[u + "/Q5"], active["A500/Q5"]
        ranks.append(
            dict(
                **head,
                source=u,
                rho500=rho(a[u][mask], a["A500"][mask]),
                rhoGW=rho(a[u][mask], a["raw"][4, mask]),
                overlap=len(sets[j] & sets[k]) / r["quota"],
                single_ce=held[j],
                damage=held[j] - baseline[0, 1],
                drop=baseline[1, 1] - acc[j],
                shared=len(sets[j] & shared),
            )
        )
assert len(audit) == 50 and len(candidates) == sum(x["plans"] for x in audit)


def summarize(data, keys, metrics, difference=False):
    groups = {}
    for row in data:
        g = tuple(row[k] for k in keys)
        groups.setdefault(g, []).append(row)
    result = []
    for g, items in groups.items():
        row = dict(zip(keys, g))
        row.update(nstates=len(items))
        row.update({k: mean(float(x[k]) for x in items) for k in metrics})
        if difference:
            v = [x["held"] for x in items]
            row.update(
                median=median(v),
                wins=sum(i < 0 for i in v),
                ties=sum(i == 0 for i in v),
                losses=sum(i > 0 for i in v),
                without91=mean(x["held"] for x in items if x["period"] != 91),
            )
        result.append(row)
    return result


for f, data in [
    ("states", audit),
    ("candidates", candidates),
    ("selected", selected),
    ("paired", pairs),
    ("single", ranks),
    (
        "correlation",
        summarize(
            ranks,
            ["source"],
            ["rho500", "rhoGW", "overlap", "damage", "drop", "shared"],
        ),
    ),
    (
        "performance",
        summarize(
            selected,
            ["source", "tag", "pool"],
            ["n", "unique", "search", "held", "damage", "drop", "oracle", "shared"],
        ),
    ),
    ("by_weight", summarize(by_weight, ["left", "right", "rule"], ["delta"])),
]:
    save(f, data)
for title, keys in [
    ("effects", ["pool", "left", "right"]),
    ("seed_effects", ["seed", "pool", "left", "right"]),
]:
    save(title, summarize(pairs, keys, ["search", "held", "acc", "swaps"], True))
print(
    len(candidates),
    len(selected),
    sum(x["distinct"] for x in audit),
    sum(x["cache"] for x in audit),
)
# Factor contrasts, paired at fixed values of the other three inclusion flags.
factor = []
for source in ["A500", "A128", "A32", "Reuse"]:
    for pool in ["mix33", "equal", "M5"]:
        grid = {
            (r["seed"], r["period"], tuple(sorted(omit[r["tag"]]))): r
            for r in selected
            if r["source"] == source and r["pool"] == pool
        }
        assert len(grid) == 800
        for (seed, period, absent), r in grid.items():
            for i in absent:
                ref = grid[seed, period, tuple(k for k in absent if k != i)]
                factor.append(
                    {
                        "source": source,
                        "pool": pool,
                        "seed": seed,
                        "period": period,
                        "added": names[53 + i],
                        "base": r["tag"],
                        "plus": ref["tag"],
                        "held": ref["held"] - r["held"],
                        "acc": ref["drop"] - r["drop"],
                        "unique": ref["unique"] - r["unique"],
                    }
                )
save("factor", factor)
save(
    "marginal",
    summarize(factor, ["source", "pool", "added"], ["held", "acc", "unique"], True),
)
