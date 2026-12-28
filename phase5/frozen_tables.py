"""Run locally in output/frozen_three beside ../public110/."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from frozen_policies import keys, load, models, policies, pools, score, seeds


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def rank(x):
    _, i, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - n * 0.5)[i.ravel()] / len(x)


def corr(x, y):
    if min(np.std(x), np.std(y)) < 1e-10:
        return None
    return np.corrcoef(x, y)[0, 1]


def jacc(x, y):
    a, b = set(x), set(y)
    return len(a & b) / len(a | b)


def mean(t, k):
    return np.mean([r[k] for r in t])


def aggregate(name, rows, fields, metrics):
    out = []
    for key, t in itertools.groupby(
        sorted(rows, key=lambda r: tuple(r[k] for k in fields)),
        lambda r: tuple(r[k] for k in fields),
    ):
        t = list(t)
        out.append({**dict(zip(fields, key)), **{k: mean(t, k) for k in metrics}})
    save(name, out)


layers = json.loads(Path("layout.json").read_text())["layers"]
st = np.repeat(
    [0 if len(g["names"]) > 3 else {16: 1, 32: 2, 64: 3}[g["size"]] for g in layers],
    [g["size"] for g in layers],
)
assert sum(st == 0) == 112


def activity(file):
    with open(Path("../public110") / (file + "_channels.csv"), encoding="utf8") as f:
        cells = {
            (int(r["stage"]), int(r["block"]), int(r["channel"])): int(r["inactive"])
            for r in csv.DictReader(f)
            if r["split"] == "train_native"
        }
    silent = np.zeros(2128, bool)
    for g in layers:
        if len(g["names"]) == 3:
            name = next(n for n in g["names"] if n.endswith("conv1.weight"))
            for c in range(g["size"]):
                silent[g["start"] + c] = cells[
                    int(name[5]), 1 + int(name.split(".")[1]), c
                ]
    return silent


physical = {}
for file in Path(".").glob("compact_*.jsonl"):
    for line in file.read_text().splitlines():
        r = json.loads(line)
        k = (r["label"], tuple(r["plan"]))
        if k in physical:
            assert physical[k] == r
        physical[k] = r
locked = {
    (r["label"], r["budget"], r["seed"], r["policy"]): r["rule"]
    for r in json.loads(Path("locked.json").read_text())
}
conflicts = []
pairwise = []
div = []
sizes = []
candidate = []
res = []
transfer = []
for label, file in zip(models, ["current", "mit", "img"]):
    silent = activity(file)
    live = (st > 0) & ~silent
    data = load(label)
    ids_all = []
    for seed in seeds:
        z = np.load(f"{label}_{seed}.npz")
        raw = z["raw"]
        n = z["n"]
        ids_all.extend(z["ids"][:1128])
        assert np.isfinite(raw).all()
        for source, mask in [("full", np.ones(2128, bool)), ("live", live)]:
            ranks = np.array([rank(v[mask]) for v in raw])
            for i, j in itertools.combinations(range(5), 2):
                conflicts.append(
                    {
                        "model": label,
                        "seed": seed,
                        "scope": source,
                        "k1": keys[i],
                        "k2": keys[j],
                        "rho": corr(ranks[i], ranks[j]),
                    }
                )
        for idx in [3, 4]:
            for beta in [0, 0.25, 0.5, 1.0]:
                sample = live & (st >= 2)
                x = raw[idx, sample] / n[sample] ** beta
                pct = rank(x) * 100
                sizes.append(
                    {
                        "model": label,
                        "seed": seed,
                        "criterion": keys[idx],
                        "beta": beta,
                        "rho_size": corr(rank(n[sample]), pct),
                        "s2": pct[st[sample] == 2].mean(),
                        "s3": pct[st[sample] == 3].mean(),
                    }
                )
    assert len(set(ids_all)) == 5640
    for q, t in data.items():
        for seed, v in t.items():
            base = {"model": label, "budget": q, "seed": seed}
            first = json.loads(
                Path(f"{label}_{seed}.jsonl").read_text().splitlines()[0]
            )
            eq = v["equal"]

            def info(r, first=first, eq=eq, live=live, silent=silent):
                a = r["plan"]
                return {
                    "removed_active": int(live[a].sum()),
                    "silent": int(silent[a].sum()),
                    "shared": int((st[a] == 0).sum()),
                    "s1": int((st[a] == 1).sum()),
                    "s2": int((st[a] == 2).sum()),
                    "s3": int((st[a] == 3).sum()),
                    "swap": len(set(a) - set(eq["plan"])),
                    "search": score(r),
                    "diag": score(r, "diag"),
                    "loss": score(r, "val"),
                    "damage": score(r, "val") - score(first, "val"),
                    "drop": score(first, "acc") - score(r, "acc"),
                    "gain": score(eq, "val") - score(r, "val"),
                    "diag_gain": score(eq, "diag") - score(r, "diag"),
                    "search_gain": score(eq) - score(r),
                }

            for k, r in v.items():
                candidate.append(dict(**base, rule=k, **info(r)))
            for i, j in itertools.combinations(keys, 2):
                pairwise.append(
                    dict(**base, k1=i, k2=j, jacc=jacc(v[i]["plan"], v[j]["plan"]))
                )
            for name, cands in pools(v).items():
                distinct = {tuple(v[k]["plan"]): v[k] for k in cands}
                rlist = list(distinct.values())
                jj = [jacc(x, y) for x, y in itertools.combinations(distinct, 2)]
                ac = [score(r, "val") for r in rlist]
                div.append(
                    dict(
                        **base,
                        pool=name,
                        count=len(cands),
                        unique=len(rlist),
                        pair_jacc=np.mean(jj) if jj else 1,
                        union=len(set().union(*distinct)),
                        distinct_loss=len({round(x, 6) for x in ac}),
                        oracle_gain=score(eq, "val") - min(ac),
                        spread=max(ac) - min(ac),
                    )
                )
            chosen = policies(t, seed)
            for policy, k in chosen.items():
                assert locked[label, q, seed, policy] == k
                r = v[k]
                a = tuple(r["plan"])
                p = physical[label, a]
                u = physical[label, ()]
                e = physical[label, tuple(eq["plan"])]
                res.append(
                    dict(
                        **base,
                        policy=policy,
                        rule=k,
                        **info(r),
                        test_acc=p["test_acc"],
                        test_drop=u["test_acc"] - p["test_acc"],
                        test_ce=p["test_ce"],
                        test_gain=p["test_acc"] - e["test_acc"],
                        ce_gain=e["test_ce"] - p["test_ce"],
                        mac_drop=100 * (1 - p["mac"] / u["mac"]),
                        param_drop=100 * (1 - p["params"] / u["params"]),
                        err=p["err"],
                    )
                )
            for mode in ["local", "expanded", "calibrated"]:
                for ref in ["equal", mode + "_fixed", "best_single_fixed"]:
                    l, r = [v[chosen[k]] for k in [mode, ref]]
                    a, b = [physical[label, tuple(x["plan"])] for x in [l, r]]
                    transfer.append(
                        dict(
                            **base,
                            mode=mode,
                            ref=ref,
                            different=int(l["plan"] != r["plan"]),
                            search=score(r) - score(l),
                            diag=score(r, "diag") - score(l, "diag"),
                            validation=score(r, "val") - score(l, "val"),
                            test_ce=b["test_ce"] - a["test_ce"],
                            test_pp=a["test_acc"] - b["test_acc"],
                            mac_pct=100 * (a["mac"] - b["mac"]) / 253155584,
                        )
                    )
save("conflict", conflicts)
save("pairwise", pairwise)
save("diversity", div)
save("size", sizes)
save("candidates", candidate)
save("policy", res)
save("comparisons", transfer)
aggregate("summary", res, ["model", "budget", "policy"], list(res[0])[5:])
aggregate("space", div, ["model", "budget", "pool"], list(div[0])[4:])
aggregate("bias", sizes, ["model", "criterion", "beta"], ["rho_size", "s2", "s3"])
aggregate("spearman", conflicts, ["model", "scope", "k1", "k2"], ["rho"])
aggregate("paired", transfer, ["model", "budget", "mode", "ref"], list(transfer[0])[5:])
print(len(physical), len(candidate), len(res), max(r["err"] for r in res))
