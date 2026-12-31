"""Only for the authorized strict ResNet-56 training study."""

import copy
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from budget56 import ARMS, KEY, ROOT, project, require
from guard import possible, resources, within
from guard import widths as budget_widths
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(ROOT / "phase12"))
sys.path.insert(0, str(ROOT / "phase11"))
import train
from network import check, compact, keep, mask, setup
from paper import Paper
from pretrain_origin import dataset
from train import (
    augment,
    bank,
    checkpoint,
    choose,
    hooks,
    log,
    metrics,
    probe,
    save,
    score,
    sizes,
    tick,
)


def stratified(y, seed):
    rng = np.random.default_rng(seed)
    nc = len(set(y))
    order = np.stack([rng.permutation(np.flatnonzero(y == k)) for k in range(nc)])
    tr, search, diag, val = np.split(
        order, [40000 // nc, 45000 // nc, 47500 // nc], axis=1
    )

    def chunks(a, n):
        return np.stack([rng.permutation(v.flatten()) for v in np.split(a, n, axis=1)])

    ids = {
        "train": tr.flatten(),
        "search": chunks(search, 10),
        "diagnostic": chunks(diag, 5),
        "validation": val.flatten(),
    }
    assert np.array_equal(
        np.sort(np.concatenate([v.flatten() for v in ids.values()])), np.arange(50000)
    )
    return ids


def main(arm, smoke, seed=42):
    assert arm in ARMS
    start = tick()
    m, layers, count, sha, x, y, ids, norm = setup(56)
    assert seed in (0, 1, 2, 42, 123)
    labels_cpu = y.cpu().numpy()
    assert all(np.array_equal(ids[k], v) for k, v in stratified(labels_cpu, 42).items())
    ids = stratified(labels_cpu, seed)
    train.SEED = seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    assert count == 1072
    bs = testbs = 128
    val = ids["validation"]
    vx, vy = norm(x[val]), y[val]
    tr = torch.tensor(ids["train"], device="cuda")
    full = torch.arange(len(y), device="cuda")
    assert len(tr) == 40000 and len(full) == 50000
    if smoke:
        tx, ty = vx[:250], vy[:250]
        tr, full = tr[: 3 * bs], full[: 3 * bs]
    else:
        data, labels = dataset(ten=True)
        tx = norm(
            torch.tensor(data, device="cuda").permute(0, 3, 1, 2).contiguous().float()
            / 255
        )
        ty = torch.tensor(labels, device="cuda")
    np.savez("ids.npz", **ids)
    warm, P, T = (1, 100, 1) if smoke else (5, 100, 300)
    total = 536
    steps = math.ceil(len(tr) / bs)
    weights = bank(56, arm)
    quotas = np.diff([(2 * j * total + P) // (2 * P) for j in range(P + 1)]).tolist()
    dense = metrics(m, tx, ty, testbs)
    paper = Paper(arm)
    paper.initial(m, dense, smoke)
    assert paper.dense == {"flops": 255231232, "params": 853018}
    save(
        "meta.json",
        {
            "seed": seed,
            "net": 56,
            "arm": arm,
            "smoke": smoke,
            "rev": os.environ["REV"],
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch": str(torch.__version__),
            "weights": weights,
            "checkpoint": sha,
            "quotas": quotas,
            "layers": layers,
            "dense": dense,
            "initial": sizes(m, vx),
            "config": {
                "warm": warm,
                "prune": P,
                "ft": T,
                "prune_lr": 0.01,
                "prune_wd": 0.0001,
                "ft_lr": 0.03,
                "ft_wd": 0.0005,
                "bs": 128,
                "momentum": 0.9,
                "Fcut": 51,
                "Pcut": 56,
                "tol": 0.25,
            },
        },
    )
    opt = torch.optim.SGD(
        m.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4, foreach=True
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, warm + P)
    used = set()
    lastids = set()
    for epoch in range(warm + P):
        begin = tick()
        m.train()
        p = epoch - warm
        xx, yy = augment(x, y, tr, epoch, norm)
        losses = torch.zeros((), device="cuda")
        for j, (xb, yb) in enumerate(zip(xx.split(bs), yy.split(bs))):
            opt.zero_grad(set_to_none=True)
            if p >= 0 and j == 0:
                vals = {}
                hs = hooks(m, layers, vals)
            loss = cross_entropy(m(xb), yb)
            losses += loss.detach() * len(yb)
            loss.backward()
            if p >= 0 and j == 0:
                for h in hs:
                    h.remove()
                begin_score = tick()
                z = score(m, layers, count, vals, opt)
                t = tick()
                q = quotas[p]
                raw = [choose(z, w, layers, used, q) for w in weights]
                before_guard = tick()
                cache = {}
                plans = [
                    project(used, r, np.asarray(w, np.float32) @ z, cache)
                    for r, w in zip(raw, weights)
                ]
                guard_s = tick() - before_guard
                unique = list(dict.fromkeys(plans))
                after_gen = tick()
                virtual = copy.deepcopy(m).eval()

                # Each plan starts from the exact same parameters and BN state.
                def evaluate(plan, subset, virtual=virtual, p=p):
                    virtual.load_state_dict(m.state_dict())
                    mask(virtual, layers, plan)
                    ix = ids[subset][p % len(ids[subset])]
                    return probe(virtual, norm(x[ix]), y[ix])

                cost = (
                    {k: evaluate(k, "search") for k in unique}
                    if len(unique) > 1
                    else {}
                )
                ix = min(
                    range(len(weights)),
                    key=lambda i: sum(cost[plans[i]]) if cost else 0,
                )
                picked = plans[ix]
                decided = tick()
                refs = {}
                for a in "ABC":
                    w = bank(56, a)[0]
                    r = choose(z, w, layers, used, q)
                    refs[a + "_raw"] = r
                    refs[a] = project(used, r, np.asarray(w, np.float32) @ z, cache)
                allplans = list(dict.fromkeys([*unique, *raw, *refs.values()]))
                diag = {k: evaluate(k, "diagnostic") for k in [(), *allplans]}
                for k in dict.fromkeys([*raw, picked]):
                    if k not in cost:
                        cost[k] = evaluate(k, "search")
                native = min(range(len(raw)), key=lambda j: sum(cost[raw[j]]))
                assert possible(budget_widths(used | set(picked)), KEY)
                counts = resources(budget_widths(used | set(picked)))
                diag_end = tick()
                assert (
                    choose(z, weights[ix], layers, used, q) == raw[ix]
                    and project(
                        used, raw[ix], np.asarray(weights[ix], np.float32) @ z, cache
                    )
                    == picked
                    and len(picked) == q
                    and not used.intersection(picked)
                )
                np.savez_compressed(f"scores/{p:03d}.npz", z=z, used=sorted(used))
                used.update(picked)
                assert len(used) == sum(quotas[: p + 1])
                active = []
                for g in layers:
                    assert keep(g, used)

                    def indices(values, g=g):
                        return [
                            u - g["start"]
                            for u in values
                            if g["start"] <= u < g["start"] + g["size"]
                        ]

                    new, old = indices(picked), indices(lastids)
                    if new or old:
                        scale = torch.ones(g["size"], device="cuda")
                        scale[old] = 0
                        active.append(
                            (
                                scale,
                                torch.tensor(new, device="cuda", dtype=torch.long),
                                [m.get_parameter(k) for k in g["names"]],
                            )
                        )
                lastids = used.copy()
                record = {
                    "period": p + 1,
                    "guard_s": guard_s,
                    "flops": int(counts[0]),
                    "params": int(counts[1]),
                    "raw_map": [allplans.index(k) for k in raw],
                    "native": native,
                    "viable": len({a for a, b in zip(raw, plans) if a == b}),
                    "changed_weights": native != ix,
                    "changed_groups": len(set(raw[native]) - set(picked)),
                    "same_weight_swaps": len(set(raw[ix]) - set(picked)),
                    "native_repair": len(set(raw[native]) - set(plans[native])),
                    "delta_ce": (sum(diag[picked]) - sum(diag[raw[native]])) / 4,
                    "raw_unique": len(set(raw)),
                    "quota": q,
                    "alpha": weights[ix],
                    "winner": ix,
                    "chosen": picked,
                    "unique": len(unique),
                    "map": [unique.index(k) for k in plans],
                    "sets": [
                        {"ids": k, "search": cost.get(k), "held": diag[k]}
                        for k in allplans
                    ],
                    "references": {k: allplans.index(v) for k, v in refs.items()},
                    "base": diag[()],
                    "search_index": p % 10,
                    "diagnostic_index": p % 5,
                    "score_s": t - begin_score,
                    "generation_s": after_gen - t,
                    "decision_s": decided - t,
                    "diagnostic_s": diag_end - decided,
                    "search_fw": 4 * len(unique) if len(unique) > 1 else 0,
                    "extra_fw": 4
                    * (
                        1
                        + len(allplans)
                        + len(cost)
                        - (len(unique) if len(unique) > 1 else 0)
                    ),
                    "widths": [len(keep(g, used)) for g in layers],
                }
                del virtual, evaluate
            opt.step()
            if p >= 0:
                # HESSO group shrinkage with zero-based within-period index.
                with torch.no_grad():
                    for scale, new, params in active:
                        scale[new] = (steps - j - 1) / (steps - j)
                        for v in params:
                            v.mul_(scale.view(-1, *([1] * (v.ndim - 1))))
        if p >= 0:
            assert all(
                torch.count_nonzero(v.detach()[scale == 0]).item() == 0
                for scale, new, params in active
                for v in params
            )
            log("periods", **record, verified=True)
        val_metrics = metrics(m, vx, vy, 250)
        log(
            "epochs",
            epoch=epoch + 1,
            period=p + 1,
            stage="prune" if p >= 0 else "warm",
            lr=opt.param_groups[0]["lr"],
            loss=float(losses / len(tr)),
            val=val_metrics,
            seconds=tick() - begin,
        )
        sched.step()
        if epoch == warm - 1 or (p >= 0 and (p + 1) % 10 == 0):
            checkpoint(
                f"checkpoints/epoch_{epoch + 1}.pt",
                model=m.state_dict(),
                selected=sorted(used),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
            )
    assert len(used) == total
    net, widths = compact(m, layers, used)
    verified = check(m, net, vx, vy)
    pruned = metrics(net, tx, ty, testbs)
    stats = paper.profile(net)
    assert within(budget_widths(used), KEY)
    assert [stats["flops"], stats["params"]] == resources(budget_widths(used)).tolist()
    assert verified["different"] == 0
    save(
        "thop.json",
        dict(
            dense=paper.dense,
            compact=stats,
            **{k + "_cut": 100 * (1 - stats[k] / v) for k, v in paper.dense.items()},
        ),
    )
    save(
        "pruned.json",
        {
            "check": verified,
            "pruned": pruned,
            "compact": sizes(net, vx),
            "selected": sorted(used),
            "widths": widths,
        },
    )
    checkpoint(
        "checkpoints/pruned_initial.pt", model=net.state_dict(), selected=sorted(used)
    )
    opt = torch.optim.SGD(
        net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4, foreach=True
    )
    opt.param_groups[0]["lr"] = 0.03
    ft_sched = paper.schedule(opt, math.ceil(len(full) / bs), 0, T)
    best = -1
    history = []
    for e in range(1, T + 1):
        begin = tick()
        lr = opt.param_groups[0]["lr"]
        net.train()
        xx, yy = augment(x, y, full, 1000 + e, norm)
        losses = torch.zeros((), device="cuda")
        for xb, yb in zip(xx.split(bs), yy.split(bs)):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
            ft_sched.step()
            losses += loss.detach() * len(yb)
        assert ft_sched.last_epoch == e * math.ceil(len(full) / bs)
        test = metrics(net, tx, ty, testbs)
        history.append(test["top1"])
        log(
            "epochs",
            stage="ft",
            epoch=e,
            lr=lr,
            n=len(full),
            steps=len(xx.split(bs)),
            loss=float(losses / len(full)),
            test=test,
            seconds=tick() - begin,
        )
        if test["top1"] > best:
            best = test["top1"]
            checkpoint(
                "checkpoints/best.pt",
                model=net.state_dict(),
                epoch=e,
                selected=sorted(used),
            )
        if e == T or e % 25 == 0:
            checkpoint(
                "checkpoints/last.pt",
                model=net.state_dict(),
                epoch=e,
                selected=sorted(used),
                optimizer=opt.state_dict(),
            )
    for k, expected in [("last", history[-1]), ("best", best)]:
        net.load_state_dict(
            torch.load(f"checkpoints/{k}.pt", weights_only=True, map_location="cpu")[
                "model"
            ]
        )
        assert metrics(net, tx, ty, testbs)["top1"] == expected
    save(
        "final.json",
        {
            "best": best,
            "best_epoch": history.index(best) + 1,
            "last": history[-1],
            "last10": np.mean(history[-10:]),
            "wall_s": tick() - start,
        },
    )


if __name__ == "__main__":
    require()
    Path("checkpoints").mkdir()
    Path("scores").mkdir()
    main(
        sys.argv[2],
        "--smoke" in sys.argv,
        int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 42,
    )
