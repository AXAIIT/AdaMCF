"""Offline audit. Run in output/AdaMCF_phase5 with sibling AdaMCF_phase4."""

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

out = Path("followup")
out.mkdir(exist_ok=True)


def save(name, v):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=v[0])
        w.writeheader()
        w.writerows(v)


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines()]


def series(x, k):
    return np.array([r[k] for r in x], float)


def mean(x, k):
    return series(x, k).mean() if x else None


def tot(x, k):
    return series(x, k).sum()


def sel(r):
    return set(r["selected"])


def ids(v):
    return " ".join(map(str, sorted(v)))


seeds = range(101, 106)
arms = "EFGH"
periods = []
tracks = []
events = []
runs = []
deletions = {}
fn = {}
for s, a in itertools.product(seeds, "CDEFGH"):
    d = Path("../AdaMCF_phase4/rms" if a in "CD" else "search") / str(s) / a
    hist = rows(d / "epochs.jsonl")
    assert len(hist) == 205
    val = np.array([r["validation"]["top1"] for r in hist])
    loss = np.array([r["validation"]["loss"] for r in hist])
    logs = rows(d / "diagnostics/zo.jsonl")
    shared = {
        i
        for g in logs[0]["layers"]
        if len(g["names"]) > 3
        for i in range(g["start"], g["start"] + g["size"])
    }
    assert shared == set(range(448, 464)) | set(range(784, 816)) | set(
        range(1424, 1488)
    )

    def index(name):
        return {r["period"] + 1: r for r in logs if r["event"] == name}

    start, commit, search = index("start"), index("commit"), index("search")
    assert len(start) == len(commit) == 100
    cuts = {i: p for p, z in commit.items() for i in z["selected"]}
    assert len(cuts) == 1064
    deletions[s, a] = cuts
    ev = []
    prot = defaultdict(list)
    for p in range(1, 101):
        before = sel(start[p])
        after = sel(commit[p])
        assert commit[p]["match"]
        held = (before - after) & shared if a in arms else set()
        introduced = (after - before) & shared
        actual = after & shared
        assert hist[p + 4]["period"] == p - 1
        gain = 0.0
        specific = set()
        batchwin = 0
        guard_gain = None
        if a in arms and p in search:
            t = search[p]
            z = t["held"]
            assert held == set(t["protect"]) and after == sel(z["actual"])
            if z["actual"]["losses"]:
                v = np.subtract(z["before"]["losses"], z["actual"]["losses"])
                gain = v.mean()
                batchwin = int((v > 0).sum())
            if a in "GH":
                shadow = z["plain15" if a == "G" else "vote2"]
                no_guard = sel(shadow)
                specific = held & no_guard
                if specific:
                    guard_gain = float(
                        np.subtract(shadow["losses"], z["actual"]["losses"]).mean()
                    )
                    assert np.isfinite(guard_gain)
        for i in held:
            prot[i].append(p)
        j = p + 4
        ev.append(
            dict(
                seed=s,
                arm=a,
                p=p,
                lr=hist[j]["lr"],
                changed=int(before != after),
                gain=gain,
                protected=ids(held),
                added=ids(introduced),
                guard_only=ids(specific),
                guard_gain=guard_gain,
                micro_wins=batchwin,
                cut=ids(actual),
                cut_count=len(actual),
                redelete="",
                before=val[j - 1],
                post=val[j],
                drop=val[j - 1] - val[j],
                loss_delta=loss[j] - loss[j - 1],
                drop3=val[j - 1] - val[min(104, j + 3)],
                drop5=val[j - 1] - val[min(104, j + 5)],
                remaining=100 - p,
                others=ids(after - shared),
            )
        )
    for i, ps in prot.items():
        cp = cuts.get(i)
        assert not cp or cp > ps[-1]
        r = ev[cp - 1] if cp else {}
        tracks.append(
            dict(
                seed=s,
                arm=a,
                id=i,
                history=ids(ps),
                first=ps[0],
                last=ps[-1],
                repeats=len(ps),
                deleted=cp,
                delay=cp - ps[0] if cp else None,
                last_delay=cp - ps[-1] if cp else None,
                observed=100 - ps[0],
                guard_only=any(str(i) in ev[p - 1]["guard_only"].split() for p in ps),
                **{
                    key: r.get(key)
                    for key in [
                        "lr",
                        "before",
                        "post",
                        "drop",
                        "loss_delta",
                        "drop3",
                        "drop5",
                        "cut_count",
                    ]
                },
            )
        )
    for r in ev:
        p = r["p"]
        r["redelete"] = ids(i for i in prot if cuts.get(i) == p)
        if r["protected"]:
            times = [cuts.get(int(i)) for i in r["protected"].split()]
            events.append(
                dict(**r, deleted=times, delays=[t - p if t else None for t in times])
            )
    periods.extend(ev)
    final = json.loads((d / "final.json").read_text(encoding="utf8"))
    pr = final["pruned"]["top1"]
    ft = final["finetuned"]["top1"]
    fn[s, a] = ft
    x = [r for r in ev if r["redelete"]]
    runs.append(
        dict(
            seed=s,
            arm=a,
            net=tot(ev, "gain"),
            prot_net=tot([r for r in ev if r["protected"]], "gain"),
            nprotect=sum(bool(r["protected"]) for r in ev),
            unique=len(prot),
            later=sum(i in cuts for i in prot),
            late=sum(r["p"] > 80 for r in x),
            drop_sum=tot(x, "drop"),
            max_last=max(r["drop"] for r in ev[-20:]),
            drop_positive=sum(max(r["drop"], 0) for r in ev),
            val0=val[104],
            early=val[105:110].mean(),
            pruned=pr,
            final=ft,
            recovery=ft - pr,
            pruned_loss=final["pruned"]["loss"],
            final_loss=final["finetuned"]["loss"],
            mac=100 * (1 - final["compact"]["conv_linear_macs"] / 253155584),
        )
    )
    u = runs[-1]
    u["shared_removed"] = len(shared.intersection(cuts))
    u["changed_vs_C"] = len(cuts.keys() - deletions[s, "C"].keys())
    u["shared_saved_vs_C"] = ids((shared & deletions[s, "C"].keys()) - cuts.keys())
    u["shared_extra_vs_C"] = ids((shared & cuts.keys()) - deletions[s, "C"].keys())
    if a in arms:
        u["ex_max"] = u["net"] - max(v["gain"] for v in ev)
        u["ex_repeat"] = sum(
            v["gain"]
            for v in ev
            if not any(prot[int(i)][0] < v["p"] for i in v["protected"].split())
        )
    else:
        for k in (
            "net",
            "prot_net",
            "nprotect",
            "unique",
            "later",
            "late",
            "drop_sum",
            "ex_max",
            "ex_repeat",
        ):
            u[k] = None
        for v in ev:
            for k in ("gain", "micro_wins", "protected", "redelete"):
                v[k] = None
for r in tracks:
    r.update({k: deletions[r["seed"], k].get(r["id"]) for k in "CDEFGH"})
for name, v in [
    ("tracks", tracks),
    ("events", events),
    ("periods", periods),
    ("runs", runs),
]:
    save(name, v)
assert len(events) == 95 and sum(v["repeats"] for v in tracks) == 99
for a in ["EFGH", "E", "F", "G", "H"]:
    t = [r for r in tracks if r["arm"] in a]
    q = [r for r in t if r["deleted"]]
    x = [r for r in periods if r["arm"] in a and r["redelete"]]
    z = [r for r in events if r["arm"] in a]
    print(
        a,
        len(z),
        sum(len(r["delays"]) for r in z),
        len(t),
        len(q),
        len(x),
        sum(all(r["deleted"]) for r in z),
        sum(any(r["deleted"]) for r in z),
        sum(r["repeats"] for r in q),
    )
    if q:
        print(
            "delays",
            np.percentile(series(q, "delay"), [0, 25, 50, 75, 100]),
            mean(q, "delay"),
            mean(q, "last_delay"),
            sum(r["deleted"] > 80 for r in q),
            sum(r["deleted"] > 90 for r in q),
            "drop avg",
            mean(x, "drop"),
            max(r["drop"] for r in x),
        )
print(
    "largest",
    [
        (
            r["seed"],
            r["arm"],
            r["redelete"],
            r["p"],
            round(r["drop"], 2),
            round(r["drop3"], 2),
        )
        for r in sorted(periods, key=lambda r: -r["drop"])
        if r["redelete"]
    ][:14],
)
print(
    "specific",
    [
        (r["seed"], r["arm"], r["id"], r["history"], r["deleted"])
        for r in tracks
        if r["guard_only"]
    ],
)
# Local reference: same run, within +/-5 periods, no shared removal or protection.
linked = []
for r in periods:
    if r["arm"] not in arms or not r["redelete"]:
        continue
    nb = [
        v
        for v in periods
        if v["seed"] == r["seed"]
        and v["arm"] == r["arm"]
        and 0 < abs(v["p"] - r["p"]) <= 5
        and not v["cut"]
        and not v["protected"]
    ]
    assert nb
    linked.append(
        dict(
            **r,
            n_neighbors=len(nb),
            local=mean(nb, "drop"),
            excess=r["drop"] - mean(nb, "drop"),
            ce_excess=r["loss_delta"] - mean(nb, "loss_delta"),
        )
    )
save("matched", linked)
for lo, hi in [(1, 100), (1, 80), (81, 100), (91, 100)]:
    t = [r for r in linked if lo <= r["p"] <= hi]
    print(
        lo,
        hi,
        len(t),
        *(
            round(mean(t, k), 5)
            for k in ("drop", "local", "excess", "loss_delta", "ce_excess")
        ),
        sum(r["drop"] >= 0.99999 for r in t),
        sum(r["loss_delta"] > 0 for r in t),
        sum(r["excess"] > 0 for r in t),
    )
print(
    "delays",
    Counter(r["deleted"] is not None for r in tracks if r["repeats"] > 1),
    Counter(r["repeats"] for r in tracks),
    Counter(r["deleted"] is not None for r in tracks if r["first"] <= 80),
)
for r in tracks:
    if r["deleted"]:
        r["inc"] = int(r["deleted"] > 80)
print(
    "time",
    sum(r["delay"] <= 5 for r in tracks if r["deleted"]),
    sum(r["delay"] <= 10 for r in tracks if r["deleted"]),
)
for k in [True, False]:
    z = [r for r in events if all(r["deleted"]) == k]
    print(k, len(z), tot(z, "gain"), sum(r["gain"] > 0 for r in z))
for a in "CDEFGH":
    z = [r for r in runs if r["arm"] == a]
    print(
        a,
        *[
            round(mean(z, k), 4)
            for k in (
                "net",
                "prot_net",
                "drop_positive",
                "max_last",
                "val0",
                "early",
                "pruned",
                "recovery",
                "final",
                "final_loss",
            )
        ],
    )
print(
    "gain grouped",
    sum(r["gain"] for r in events),
    sum(r["net"] for r in runs if r["arm"] in arms),
)


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def center(v, both=False):
    v = v.reshape(-1, 4)
    return (
        v
        - v.mean(1, keepdims=True)
        - (v.mean(0, keepdims=True) - v.mean() if both else 0)
    ).flatten()


R = [r for r in runs if r["arm"] in arms]
stats = []
for metric in [
    "net",
    "ex_max",
    "ex_repeat",
    "prot_net",
    "later",
    "late",
    "unique",
    "drop_positive",
    "max_last",
    "pruned",
]:
    for y in [
        "drop_positive",
        "max_last",
        "pruned",
        "recovery",
        "early",
        "final",
        "final_loss",
    ]:
        if metric == y:
            continue
        X, Y = series(R, metric), series(R, y)
        loo = [
            corr(
                center(np.delete(X, np.s_[j * 4 : j * 4 + 4])),
                center(np.delete(Y, np.s_[j * 4 : j * 4 + 4])),
            )
            for j in range(5)
        ]
        stats.append(
            dict(
                x=metric,
                y=y,
                raw=corr(X, Y),
                seed_center=corr(center(X), center(Y)),
                double_center=corr(center(X, True), center(Y, True)),
                loo_min=min(loo),
                loo_max=max(loo),
            )
        )
save("correlation", stats)
for r in stats:
    if r["x"] == "net" or r["y"] == "final":
        print(r["x"], r["y"], np.round(list(r.values())[2:], 3))
