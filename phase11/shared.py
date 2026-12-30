"""Seed 42, no training. Run in phase11_seed42 after mirror. Lower CE is better."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

out = Path("shared")
out.mkdir(exist_ok=True)
tables = {}


def log(table, **row):
    tables.setdefault(table, []).append(row)


def tag(w):
    return "".join(str(round(5 * a)) for a in w)


def meta(d):
    return json.loads((d / "meta.json").read_bytes())


def replay(n, arm):
    root = Path("full") / str(n)
    d = root / arm
    b, target = (1008, 1023) if n == 56 else (2016, 2027)
    m = meta(d)
    layers = m["layers"]
    bank = meta(root / "G21")["weights"]
    c = meta(root / "C")["weights"][0]
    ci = bank.index(c)
    grid = arm in ("G21", "G66")
    history = []
    for i, r in enumerate(
        map(json.loads, (d / "periods.jsonl").read_bytes().splitlines())
    ):
        ctx = {"net": n, "arm": arm, "t": i + 1}
        q = r["quota"]
        base = mean(r["base"])
        with np.load(d / f"scores/{i:03d}.npz") as f:
            z = f["z"]
            free = np.ones(z.shape[1], bool)
            free[f["used"].astype(int)] = False
        groups = []
        for g in layers:
            a = g["start"]
            groups.append(a + np.flatnonzero(free[a : a + g["size"]]))

        def order(w, z=z, free=free, groups=groups):
            s = np.asarray(w, np.float32) @ z
            valid = free.copy()
            for ix in groups:
                if len(ix):
                    valid[ix[::-1][s[ix[::-1]].argmax()]] = False
            rank = np.argsort(s, kind="stable")
            return s, rank[valid[rank]]

        sets = r["sets"]
        lookup = {tuple(t["ids"]): t for t in sets}
        refs = {k: sets[v] for k, v in r["references"].items()}
        chosen = lookup[tuple(r["chosen"])]
        weights = {
            "L": [1, 0, 0],
            "Act": [0, 1, 0],
            "GW": [0, 0, 1],
            "C": c,
            "actual": r["alpha"],
        }
        orders = {k: order(w) for k, w in weights.items()}
        assert sorted(orders["actual"][1][:q]) == r["chosen"]
        assert sorted(orders["C"][1][:q]) == refs["C"]["ids"]
        ranks = {}
        for key, (s, o) in orders.items():
            rr = np.zeros(len(s), int)
            rr[o] = np.arange(1, len(o) + 1)
            ranks[key] = rr
        for gid in np.flatnonzero(free[b:]) + b:
            info = {}
            for key, (s, o) in orders.items():
                info[key] = ranks[key][gid]
                info[key + "_score"] = s[gid]
                info[key + "_limit"] = s[o[q - 1]]
            log(
                "ranks",
                **ctx,
                gid=gid,
                q=q,
                eligible=len(o),
                deleted=int(gid in r["chosen"]),
                **info,
            )
        log(
            "events",
            **ctx,
            shared=" ".join(map(str, [u for u in r["chosen"] if u >= b])),
            base=base,
            chosen=mean(chosen["held"]) - base,
            **{k: mean(t["held"]) - base for k, t in refs.items()},
        )
        if target in r["chosen"] or (target in refs["C"]["ids"] and arm == "G21"):
            key = "actual" if target in r["chosen"] else "C"
            s, o = orders[key]
            for u in list(o[: q + 1]) + [
                j for j in refs["A"]["ids"] if j not in o[: q + 1]
            ]:
                log(
                    "boundary",
                    **ctx,
                    gid=u,
                    layer=" ".join(
                        g["names"][0]
                        for g in layers
                        if g["start"] <= u < g["start"] + g["size"]
                    ),
                    **{k: v[u] for k, v in ranks.items()},
                    l1=z[0, u],
                    act=z[1, u],
                    gw=z[2, u],
                    score=s[u],
                )
        if target in r["chosen"]:
            chosen_order = orders["actual"][1]
            protected = tuple(sorted(chosen_order[chosen_order < b][:q]))
            log(
                "actual_protection",
                **ctx,
                target=target,
                alternate=next(iter(set(protected) - set(r["chosen"]))),
                found=int(protected in lookup),
            )
            for j, w in enumerate(bank):
                score, rank = order(w)
                log(
                    "sensitivity",
                    **ctx,
                    weight=tag(w),
                    included=int(target in rank[:q]),
                    score=score[target],
                    limit=score[rank[q - 1]],
                )
        if n == 110 and arm == "C" and i in (37, 38):
            prior = np.load(d / f"scores/{i - 1:03d}.npz")["z"]
            for mask in range(8):
                v = z.copy()
                for k in range(3):
                    if mask & (1 << k):
                        v[k, target] = prior[k, target]
                score, rank = order(c, v)
                log(
                    "counterfactual",
                    **ctx,
                    restore=mask,
                    rank=int(np.where(rank == target)[0][0]) + 1,
                    score=score[target],
                )
        if not grid:
            continue
        plans = [sets[r["map"][m["weights"].index(w)]] for w in bank]
        costs = np.array([mean(p["search"]) for p in plans])
        safe = [j for j, p in enumerate(plans) if max(p["ids"]) < b]
        assert safe
        win = int(costs.argmin())
        if arm == "G21":
            assert win == r["winner"]
        clean = min(safe, key=costs.__getitem__)

        def damage(t, base=base):
            return mean(t["held"]) - base

        policies = {tag(w): t for w, t in zip(bank, plans)}
        policies.update(refs)
        for cap in (0, 1):
            subset = [j for j, w in enumerate(bank) if w[0] <= cap / 5]
            assert set(subset).issubset(safe)
            policies[f"Lcap{cap}"] = plans[min(subset, key=costs.__getitem__)]
        policies["G21"] = plans[win]
        policies["safeG21"] = plans[clean]
        policies["safeSingle"] = (
            min(
                [plans[j] for j in safe if max(bank[j]) == 1],
                key=lambda t: sum(t["search"]),
            )
            if any(max(bank[j]) == 1 for j in safe)
            else None
        )
        for j, w in enumerate(bank):
            t = plans[j]
            log(
                "grid",
                **ctx,
                weight=tag(w),
                search=costs[j],
                damage=damage(t),
                shared=" ".join(map(str, [u for u in t["ids"] if u >= b])),
                selected=int(j == win),
            )
        for key in ("C", "140", "122", "A"):
            t = policies[key]
            w = (
                bank[ci]
                if key == "C"
                else [1 / 3] * 3
                if key == "A"
                else bank[[tag(v) for v in bank].index(key)]
            )
            o = order(w)[1]
            assert sorted(o[:q]) == t["ids"]
            exact = tuple(sorted(o[o < b][:q]))
            policies[key + "Protect"] = lookup.get(exact)
            if max(t["ids"]) >= b:
                nearest = min(
                    safe, key=lambda j: sum((a - x) ** 2 for a, x in zip(bank[j], w))
                )
                log(
                    "protect",
                    **ctx,
                    rule=key,
                    removed=" ".join(map(str, sorted(set(t["ids"]) - set(exact)))),
                    added=" ".join(map(str, sorted(set(exact) - set(t["ids"])))),
                    observed=int(exact in lookup),
                    fallback=tag(bank[nearest]),
                    swaps=len(set(t["ids"]) - set(plans[nearest]["ids"])),
                )
                policies[key + "Near"] = plans[nearest]
            else:
                policies[key + "Near"] = t
            policies[key + "B"] = t if max(t["ids"]) < b else refs["B"]
        for alt in ["032", "140", "122"]:
            policies["C_to_" + alt] = (
                refs["C"] if max(refs["C"]["ids"]) < b else policies[alt]
            )
            assert max(policies["C_to_" + alt]["ids"]) < b
        for u, t in enumerate(sets):
            if target not in t["ids"]:
                continue
            for v, h in enumerate(sets):
                if max(h["ids"]) < b and len(set(t["ids"]) - set(h["ids"])) == 1:
                    log(
                        "pairs",
                        **ctx,
                        source=u,
                        other=v,
                        target=target,
                        alternate=next(iter(set(h["ids"]) - set(t["ids"]))),
                        excess=damage(t) - damage(h),
                    )
        history.append((win, clean))
        forwards = {}
        for step in [1, 2, 3, 5, 10, 20, 25, 50, 100]:
            for phase in range(step if step <= 10 else 1):
                start = max(0, i - (i - phase) % step)
                for protect in [0, 1]:
                    j = history[start][protect]
                    if protect and j not in safe:
                        j = min(
                            safe,
                            key=lambda k: sum(
                                (a - x) ** 2 for a, x in zip(bank[k], bank[j])
                            ),
                        )
                    name = f"k{step}p{phase}" + ("safe" if protect else "")
                    policies[name] = plans[j]
                    pool = safe if protect else range(len(bank))
                    size = len({tuple(plans[k]["ids"]) for k in pool})
                    forwards[name] = 4 * size if size > 1 and start == i else 0
        for name, t in policies.items():
            log(
                "replay",
                **ctx,
                rule=name,
                damage=damage(t) if t else None,
                gap=damage(t) - damage(plans[clean]) if t else None,
                shared=int(max(t["ids"]) >= b) if t else None,
                match=int(t == plans[clean]) if t else None,
                search_fw=forwards.get(name, 0),
            )


for n in (56, 110):
    for arm in ("A", "B", "C", "S", "G6", "G21", "G66"):
        replay(n, arm)

groups = defaultdict(list)
for r in tables["replay"]:
    if r["gap"] is not None:
        groups[r["net"], r["arm"], r["rule"]].append(r)
for (n, arm, key), rows in groups.items():
    gaps = [r["gap"] for r in rows]
    log(
        "summary",
        net=n,
        arm=arm,
        rule=key,
        N=len(rows),
        damage=mean(r["damage"] for r in rows),
        excess=mean(gaps),
        median=np.median(gaps),
        shared=sum(r["shared"] for r in rows),
        equal_sets=sum(r["match"] for r in rows),
        G21wins=sum(v > 1e-6 for v in gaps),
        G21loss=sum(v < -1e-6 for v in gaps),
        fw=sum(r["search_fw"] for r in rows),
    )
for n in (56, 110):
    for arm in ("G21", "G66"):
        sample = [r for r in tables["grid"] if r["net"] == n and r["arm"] == arm]
        available = sorted(
            {r["weight"] for r in sample} - {r["weight"] for r in sample if r["shared"]}
        )
        for i in range(100):
            options = [
                r for r in sample if r["t"] == i + 1 and r["weight"] in available
            ]
            picked = min(options, key=lambda r: r["search"])
            log(
                "common",
                net=n,
                arm=arm,
                t=i + 1,
                count=len(available),
                weight=picked["weight"],
                damage=picked["damage"],
                **{
                    k: groups[n, arm, k][i]["damage"]
                    for k in ["032", "140", "122", "041"]
                },
            )
        # The ex-post common bank uses set membership only, never held losses.
        for start, end in [(1, 100), (1, 25), (26, 50), (51, 75), (76, 100), (35, 100)]:
            subset = [
                r
                for r in tables["common"]
                if r["net"] == n and r["arm"] == arm and start <= r["t"] <= end
            ]
            for key in sorted(
                set(available)
                | {"safeG21", "safeSingle", "C", "G21", "Lcap0", "Lcap1", "C_to_140"}
            ):
                fixed = groups[n, arm, key][start - 1 : end]
                assert len(fixed) == len(subset) == end - start + 1
                delta = [a["damage"] - r["damage"] for a, r in zip(fixed, subset)]
                log(
                    "blocks",
                    net=n,
                    arm=arm,
                    start=start,
                    end=end,
                    rule=key,
                    common=mean(r["damage"] for r in subset),
                    damage=mean(a["damage"] for a in fixed),
                    excess=mean(delta),
                    common_wins=sum(x > 1e-6 for x in delta),
                    common_losses=sum(x < -1e-6 for x in delta),
                )
        for step in (1, 2, 3, 5, 10, 20, 25, 50, 100):
            for protect in ("", "safe"):
                runs = [
                    groups[n, arm, f"k{step}p{j}" + protect]
                    for j in range(step if step <= 10 else 1)
                ]
                avg = [mean(x["damage"] for x in run) for run in runs]
                log(
                    "frequency",
                    net=n,
                    arm=arm,
                    step=step,
                    guard=int(bool(protect)),
                    first=avg[0],
                    fw=sum(x["search_fw"] for x in runs[0]),
                    nphase=len(avg),
                    avg=mean(avg),
                    low=min(avg),
                    high=max(avg),
                )
for name, rows in tables.items():
    print(name, len(rows))
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
