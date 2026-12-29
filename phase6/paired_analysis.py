"""Read-only P2 analysis. Run from p2_repeat_acf71bc with sibling p2_101_dd8daf9."""

import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

out = Path("analysis")
out.mkdir(exist_ok=True)


def read(p):
    return json.loads(Path(p).read_bytes())


def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def save(name, data):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def diff(x, y):
    return round(x - y, 10)


def best(x, pool):
    def score(k):
        return mean(x["sets"][x["choices"][k]]["search"] or [0])

    return min(pool, key=score)


def stats(v):
    n = len(v)
    # Student t quantiles at .975 and .95 for df=3,4
    two, one = {4: (3.182446305, 2.353363435), 5: (2.776445105, 2.131846786)}[n]
    se = stdev(v) / math.sqrt(n)
    mu = mean(v)
    flips = [abs(sum(x * y for x, y in zip(v, k))) for k in product((-1, 1), repeat=n)]
    return {
        "mean": mu,
        "sd": stdev(v),
        "median": median(v),
        "positive": sum(x > 0 for x in v),
        "zero": v.count(0),
        "negative": sum(x < 0 for x in v),
        "lo": mu - two * se,
        "hi": mu + two * se,
        "lower95": mu - one * se,
        "p_flip": sum(x >= abs(sum(v)) - 1e-10 for x in flips) / len(flips),
        "loo_min": min((sum(v) - x) / (n - 1) for x in v),
        "loo_max": max((sum(v) - x) / (n - 1) for x in v),
    }


assert __debug__ and Path("status").read_text().strip() == "PASSED"
protocol = read("protocol.json")
bank = protocol["pools"]["bank"]
pools = protocol["pools"]["pools"]
seeds = list(range(101, 106))
arms = "ABCEF"
assert (
    set(pools["E"]) < set(pools["F"])
    and len(pools["E"]) == 16
    and len(pools["F"]) == 58
)
result = {}
shadow = []
omitted = []
replay = []
ids = {}
trajectory = []
for s in seeds:
    for a in arms:
        d = Path("full") / str(s) / a
        m = read(d / "meta.json")
        if s == 101:
            for file in (
                "epochs.jsonl",
                "diagnostics/zo.jsonl",
                "meta.json",
                "final.json",
                "audit.json",
                "ids.npz",
            ):
                assert (d / file).read_bytes() == (
                    Path("../p2_101_dd8daf9") / d / file
                ).read_bytes()
        assert (
            m["arm"] == a
            and m["seed"] == s
            and m["rev"] == protocol["reference_rev" if s == 101 else "rev"]
        )
        assert (
            (d / "status").read_text().strip() == "PASSED"
            and m["p2"]
            and m["pool"] == pools[a]
            and m["endpoint_split"] == "test"
        )
        if not result:
            ref = m
            with np.load(d / "ids.npz") as h:
                index = {k: h[k] for k in h.files}
            assert sorted(map(len, index.values())) == [
                2500,
                2500,
                5000,
                40000,
            ] and np.array_equal(
                np.sort(np.concatenate(list(index.values()))), np.arange(50000)
            )
        assert all(
            m[k] == ref[k]
            for k in (
                "model_source",
                "checkpoint",
                "split_seed",
                "epochs",
                "steps",
                "batch_size",
                "prune_lr",
                "finetune_lr",
                "magnitude",
                "lr_schedule",
                "pruning_schedule",
                "mean",
                "std",
                "quotas",
            )
        )
        with np.load(d / "ids.npz") as h:
            assert all(np.array_equal(h[k], v) for k, v in index.items())
        f = read(d / "final.json")
        e = rows(d / "epochs.jsonl")
        tr = rows(d / "diagnostics/zo.jsonl")
        dec = [x for x in tr if x["event"] == "decision"]
        commits = [x for x in tr if x["event"] == "commit"]
        assert (
            len(list((d / "diagnostics/scores").glob("*.npz")))
            == len(dec)
            == len(commits)
            == 100
            and len(e) == 205
        )
        assert all(math.isfinite(x["train_loss"] + x["validation"]["loss"]) for x in e)
        if a == "A":
            warm = e[:5]
        assert all(
            x["validation"]["top1"] == y["validation"]["top1"]
            and abs(x["train_loss"] - y["train_loss"]) < 1e-5
            for x, y in zip(warm, e[:5])
        )
        assert [x["epoch"] for x in e if x["stage"] == "finetune"] == list(
            range(1, 101)
        )
        assert f["matched"] == 100 and f["selected"] == 1064 and not f["shortfall"]
        ids[s, a] = set()

        for p, (x, c) in enumerate(zip(dec, commits)):
            assert (
                x["period"] == c["period"] == p
                and c["match"]
                and len(c["selected"]) == c["quota"] == m["quotas"][p]
            )
            assert (
                x["raw"] == len(pools[a])
                and list(x["choices"]) == pools[a]
                and x["forwards"] == (4 * x["unique"] if x["unique"] > 1 else 0)
            )
            assert best(x, pools[a]) == x["rule"] and np.allclose(
                x["alpha"], bank[x["rule"]]
            )
            j = x["choices"][x["rule"]]
            assert (
                sorted(c["selected"]) == x["sets"][j]["ids"]
                and c["selected"] == x["held"]["actual"]["selected"]
            )
            ids[s, a].update(c["selected"])
            assert len(ids[s, a]) == ((p + 1) * 1064 + 50) // 100
            if a == "F":
                k = best(x, pools["E"])
                i = x["choices"][k]
                assert (
                    k == x["shadow"]
                    and sorted(x["held"]["E"]["selected"]) == x["sets"][i]["ids"]
                )
                delta = mean(x["held"]["E"]["losses"]) - mean(
                    x["held"]["actual"]["losses"]
                )
                gap = (
                    mean(x["sets"][i]["search"]) - mean(x["sets"][j]["search"])
                    if i != j
                    else 0
                )
                assert gap >= -1e-10 and (i != j or delta == 0)
                extra = [z for z in pools["F"] if z in pools["E"] or z == "random1"]
                w = best(x, extra)
                l = x["choices"][w]
                lookup = {
                    tuple(sorted(t["selected"])): mean(t["losses"])
                    for t in x["held"].values()
                }
                h = lookup.get(tuple(x["sets"][l]["ids"]))
                replay.append(
                    {
                        "seed": s,
                        "period": p + 1,
                        "rule": w,
                        "changed_vs_E": int(l != i),
                        "same_as_F": int(l == j),
                        "held_gap": None
                        if h is None
                        else h - mean(x["held"]["actual"]["losses"]),
                        "unique": len({x["choices"][z] for z in extra}),
                    }
                )
                shadow.append(
                    {
                        "seed": s,
                        "period": p + 1,
                        "F": x["rule"],
                        "E": k,
                        "covered": int(x["rule"] in pools["E"]),
                        "same": int(i == j),
                        "search_gap": gap,
                        "held_gap": delta,
                        "swaps": len(
                            set(c["selected"]) - set(x["held"]["E"]["selected"])
                        ),
                        "unique_E": len({x["choices"][v] for v in pools["E"]}),
                        "unique_F": x["unique"],
                    }
                )
        pr = f["pruned"]["top1"]
        ft = f["finetuned"]["top1"]
        vals = [x["validation"]["top1"] for x in e[104:]]
        for t, x in enumerate(vals):
            trajectory.append(
                {
                    "seed": s,
                    "arm": a,
                    "ft_epoch": t,
                    "validation_top1": x,
                    "validation_ce": e[104 + t]["validation"]["loss"],
                }
            )
        result[s, a] = {
            "seed": s,
            "arm": a,
            "pruned": pr,
            "final": ft,
            "recovery": diff(ft, pr),
            "test_ce": f["finetuned"]["loss"],
            "params": f["compact"]["params"],
            "mac_m": f["compact"]["conv_linear_macs"] / 1e6,
            "mac_cut": 100 * (1 - f["compact"]["conv_linear_macs"] / 253155584),
            "val0": vals[0],
            "val1_10": mean(vals[1:11]),
            "val11_50": mean(vals[11:51]),
            "val51_100": mean(vals[51:]),
            "val_last10": mean(vals[-10:]),
            "val100": vals[-1],
            "shared": sum(len(x["shared"]) for x in dec),
            "changes": sum(x["changed"] for x in dec),
            "unique": sum(x["unique"] for x in dec),
            "forwards": sum(x["forwards"] for x in dec),
            "decision_s": sum(x["decision_s"] for x in dec),
            "diagnostic_s": sum(x["diagnostic_s"] for x in dec),
            "wall_min": read(d / "audit.json")["wall_s"] / 60,
            "held_vs_equal": mean(
                mean(x["held"]["actual"]["losses"]) - mean(x["held"]["equal"]["losses"])
                for x in dec
            ),
        }
assert sorted(ref["quotas"]) == [10] * 36 + [11] * 64
save("runs", list(result.values()))
save("shadow", shadow)
save("validation", trajectory)
pairs = ["EC", "FC", "EF", "EA", "FA", "EB", "FB", "CA", "CB", "AB"]
group = []
paired = []
details = []
for a, b in pairs:
    for s in seeds:
        u, v = result[s, a], result[s, b]
        details.append(
            dict(
                seed=s,
                pair=a + b,
                **{k: diff(u[k], v[k]) for k in list(u)[2:]},
                different_ids=len(ids[s, a] - ids[s, b]),
                jaccard=len(ids[s, a] & ids[s, b]) / len(ids[s, a] | ids[s, b]),
            )
        )
save("differences", details)
for subset in (seeds, seeds[1:]):
    for a in arms:
        r = [result[s, a] for s in subset]
        group.append(
            dict(
                n=len(r),
                arm=a,
                **{k: mean(x[k] for x in r) for k in list(r[0])[2:]},
                final_sd=stdev(x["final"] for x in r),
                pruned_sd=stdev(x["pruned"] for x in r),
            )
        )
    for pair in pairs:
        for k in (
            "pruned",
            "final",
            "recovery",
            "test_ce",
            "mac_m",
            "wall_min",
            "val_last10",
        ):
            v = [x[k] for x in details if x["pair"] == pair and x["seed"] in subset]
            paired.append(dict(n=len(subset), pair=pair, metric=k, **stats(v)))
save("groups", group)
save("paired", paired)
for k in sorted({x["F"] for x in shadow if not x["same"]}):
    g = [x for x in shadow if not x["same"] and x["F"] == k]
    omitted.append(
        {
            "rule": k,
            "count": len(g),
            "seeds": len({x["seed"] for x in g}),
            "total_held_gap": sum(x["held_gap"] for x in g),
            "F_better": sum(x["held_gap"] > 0 for x in g),
        }
    )
save("omitted", sorted(omitted, key=lambda x: -x["count"]))

save("replay17", replay)
ss = []
for s in [*seeds, None]:
    g = [x for x in shadow if s is None or x["seed"] == s]
    r = [x for x in replay if s is None or x["seed"] == s]
    delta = [x["held_gap"] for x in g if not x["same"]]
    ss.append(
        {
            "seed": s or "all",
            "same": sum(x["same"] for x in g),
            "covered": sum(x["covered"] for x in g),
            "different": len(delta),
            "E_better": sum(x < 0 for x in delta),
            "F_better": sum(x > 0 for x in delta),
            "search_gap": mean(x["search_gap"] for x in g),
            "held_gap": mean(x["held_gap"] for x in g),
            "same17": sum(x["same_as_F"] for x in r),
            "changed17": sum(x["changed_vs_E"] for x in r),
            "unknown17": sum(x["held_gap"] is None for x in r),
        }
    )
save("shadow_by_seed", ss)
# Verify the reconstructed summary against the live report.
with open("full_report/summary.csv", encoding="utf-8-sig") as fh:
    original = list(csv.DictReader(fh))
assert len(original) == 25
for row in original:
    a = result[int(row["seed"]), row["arm"]]
    assert all(
        float(row[k]) == a[k]
        for k in ["final", "pruned", "params", "unique", "forwards"]
    )
    assert abs(float(row["MACs"]) * 1e-6 - a["mac_m"]) < 1e-7
print(ss[-1])
