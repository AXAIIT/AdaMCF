"""Search-only pool design and leave-one-batch-out evaluation. Tests never select pool members."""

import json

import numpy as np
from transfer_analysis import Data, family, group, large, models, out, qs, seeds, write


def coverage(d, h):
    x = d.x[h]["search"]
    gain = x[0] - x
    return (
        np.maximum(gain, 0) / gain.max() if gain.max() > 1e-6 else np.zeros_like(gain)
    )


def greedy(d, states, absolute=False):
    # Max coverage of relative search gains. Secondary value: useful near-optima for redundancy.
    a = np.stack([coverage(d, h) for h in states])
    hot = a.max(1) > 0
    scale = (
        np.array(
            [max(0.0, d.x[h]["search"][0] - min(d.x[h]["search"])) for h in states]
        )
        if absolute
        else np.ones(len(a))
    )
    scale = scale[hot]
    a = a[hot]
    assert len(a)
    chosen = [0]
    best = np.zeros(len(a))
    counts = np.zeros(len(a))
    for _ in range(15):
        gains = (
            scale[:, None]
            * (np.maximum(0, a - best[:, None]) + 0.1 * a**2 / (1 + counts[:, None]))
        ).mean(0)
        gains[chosen] = -np.inf
        i = int(np.argmax(gains))
        chosen.append(i)
        best = np.maximum(best, a[:, i])
        counts += a[:, i] ** 2
    return chosen


def farthest(d):
    w = np.array([r["alpha"] for r in d.rows["P2", 101, 11]])
    chosen = [0, d.names.index("GW")]
    while len(chosen) < 16:
        dist = np.linalg.norm(w[:, None] - w[chosen][None, :], axis=-1).min(1)
        chosen.append(int(dist.argmax()))
    return chosen


def shapley(v):
    # Exact Shapley of a best-of-set game, conditional on the equal baseline.
    ix = np.argsort(v)
    u = v[ix]
    x = np.zeros(len(ix))
    x[ix] = np.cumsum(np.diff(u, prepend=0) / np.arange(len(u), 0, -1))
    assert abs(x.sum() - max(v)) < 1e-8
    return x


def contributions(d):
    t = []
    families = []
    allids = list(range(58))
    for h in d.rows:
        m, s, q = h
        v = d.x[h]
        x = v["search"]
        y = v["val"]
        k = d.pick(h, allids)
        order = np.argsort(x, kind="stable")
        utility = np.maximum(x[0] - x, 0)
        phi = shapley(utility)
        rel = shapley(coverage(d, h))
        plans = [tuple(r["plan"]) for r in d.rows[h]]
        n = len(set(plans))
        context = {"model": m, "seed": s, "q": q}
        for i, name in enumerate(d.names):
            alt = order[1] if k == i else k
            t.append(
                dict(
                    **context,
                    rule=name,
                    family=family(name),
                    win=int(i == k),
                    strict=int(i == k and x[alt] - x[k] > 1e-6),
                    tied=int(x[i] - x[k] <= 1e-6),
                    alone=int(plans.count(plans[i]) == 1),
                    search_marginal=x[alt] - x[k],
                    val_marginal=y[alt] - y[k],
                    diag_marginal=v["diag"][alt] - v["diag"][k],
                    test_marginal=d.compare(h, k, alt)["test_pp"]
                    if m == "P2"
                    else None,
                    shapley=phi[i],
                    relative=rel[i],
                    own_val_gain=y[0] - y[i],
                )
            )
        for name in ["single", "local3", "local10", "random", "equal"]:
            pool = [i for i, key in enumerate(d.names) if family(key) != name]
            a = d.pick(h, pool)
            families.append(
                dict(
                    **context,
                    family=name,
                    wins=int(family(d.names[k]) == name),
                    saved=n - d.cost(h, pool),
                    search_lost=x[a] - x[k],
                    val_lost=y[a] - y[k],
                    diag_lost=v["diag"][a] - v["diag"][k],
                    pp_lost=d.compare(h, k, a)["test_pp"],
                )
            )
    write("contribution_detail", t)
    write("families", families)
    result = []
    for model in ["all"] + models:
        for i, k in enumerate(d.names):
            rows = [
                r
                for r in t
                if r["rule"] == k
                and r["q"] in large
                and (model == "all" or r["model"] == model)
            ]
            result.append(
                dict(
                    model=model,
                    rule=k,
                    family=family(k),
                    alpha=d.rows["P2", 101, 11][i]["alpha"],
                    n=len(rows),
                    test_marginal=sum(v["test_marginal"] for v in rows)
                    if model == "P2"
                    else None,
                    **{
                        key: sum(r[key] for r in rows)
                        for key in [
                            "win",
                            "strict",
                            "tied",
                            "alone",
                            "search_marginal",
                            "val_marginal",
                            "diag_marginal",
                            "shapley",
                            "relative",
                            "own_val_gain",
                        ]
                    },
                )
            )
    write("contributions", result)


def evaluate(d):
    contributions(d)
    pooldefs = []
    cases = []
    randoms = []
    grid = farthest(d)
    allids = list(range(58))
    for m in models:
        for s in seeds:
            train = [h for h in d.rows if h[1] != s and h[2] in large]
            order = greedy(d, train)
            weighted = greedy(d, train, True)
            external = greedy(d, [h for h in train if h[0] != m])
            rng = np.random.default_rng(802 + s)
            # No data tuned on the held-out batch. Random subsets share equal and draw from all other rules.
            draws = np.array(
                [
                    [0] + rng.permutation(np.arange(1, 58))[:15].tolist()
                    for _ in range(500)
                ]
            )
            for size in [8, 12, 16]:
                pooldefs.append(
                    {
                        "model": m,
                        "seed": s,
                        "size": size,
                        "pool": " ".join(d.names[i] for i in order[:size]),
                    }
                )
            for q in qs:
                h = (m, s, q)
                full = d.pick(h, allids)
                alternatives = {
                    "full": allids,
                    "local10": [
                        i for i, k in enumerate(d.names) if family(k) == "local3"
                    ],
                }
                for size in [8, 12, 16]:
                    alternatives["cv" + str(size)] = order[:size]
                    alternatives["weighted" + str(size)] = weighted[:size]
                    alternatives["external" + str(size)] = external[:size]
                    alternatives["grid" + str(size)] = grid[:size]
                    chosen = np.min(
                        np.where(
                            d.x[h]["search"][draws[:, :size]]
                            == np.min(
                                d.x[h]["search"][draws[:, :size]], axis=1, keepdims=True
                            ),
                            draws[:, :size],
                            99,
                        ),
                        1,
                    )
                    vals = [d.compare(h, int(i)) for i in chosen]
                    randoms.append(
                        {
                            "model": m,
                            "seed": s,
                            "q": q,
                            "size": size,
                            "mean_val_gain": np.mean([r["val_gain"] for r in vals]),
                            "test_pp": np.mean([r["test_pp"] for r in vals])
                            if m == "P2" and all(v["test_pp"] is not None for v in vals)
                            else None,
                            "hit": np.mean(chosen == full),
                        }
                    )
                for tag, pool in alternatives.items():
                    i = d.pick(h, pool)
                    cost = d.cost(h, pool)
                    cases.append(
                        dict(
                            model=m,
                            seed=s,
                            q=q,
                            mode=tag,
                            rule=d.names[i],
                            winner=int(i == full),
                            same=int(d.rows[h][i]["plan"] == d.rows[h][full]["plan"]),
                            unique=cost,
                            forward500=cost if cost > 1 or i != 0 else 0,
                            full_unique=d.cost(h, allids),
                            **d.compare(h, i),
                        )
                    )
    write("folds", pooldefs)
    write("pool_cases", cases)
    write("random", randoms)
    group("pool_result", cases, ["model", "q", "mode"], list(cases[0])[5:])
    group(
        "random_result",
        randoms,
        ["model", "q", "size"],
        ["mean_val_gain", "test_pp", "hit"],
    )
    locked = greedy(d, [h for h in d.rows if h[2] in large])
    manifest = [
        {
            "order": ix + 1,
            "rule": d.names[i],
            "alpha": d.rows["P2", 101, 11][i]["alpha"],
        }
        for ix, i in enumerate(locked)
    ]
    (out / "proposed.json").write_text(json.dumps(manifest, indent=2))
    (out / "weighted.json").write_text(
        json.dumps(
            [
                {
                    "order": j + 1,
                    "rule": d.names[i],
                    "alpha": d.rows["P2", 101, 11][i]["alpha"],
                }
                for j, i in enumerate(
                    greedy(d, [h for h in d.rows if h[2] in large], True)
                )
            ],
            indent=2,
        )
    )
    # Descriptive all-data pool; do not confuse with held-out production estimates.
    frozen = []
    for h in d.rows:
        for size in [8, 12, 16]:
            pool = locked[:size]
            i = d.pick(h, pool)
            frozen.append(
                dict(
                    model=h[0],
                    seed=h[1],
                    q=h[2],
                    size=size,
                    rule=d.names[i],
                    unique=d.cost(h, pool),
                    **d.compare(h, i),
                )
            )
    write("refit", frozen)


if __name__ == "__main__":
    evaluate(Data())
