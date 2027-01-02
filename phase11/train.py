"""Seed 42 paired spatial ablation. Run in a dedicated per-arm directory."""

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from network import check, compact, keep, mask, setup
from torch.nn.functional import cross_entropy

SEED = 42


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def save(name, data):
    tmp = Path(name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(name)


def log(name, **data):
    with open(name + ".jsonl", "a") as f:
        print(json.dumps(data, allow_nan=False), file=f)


def checkpoint(name, **data):
    torch.save(data, name + ".tmp")
    Path(name + ".tmp").replace(name)


def bank(net, arm):
    if arm == "A":
        return [[1 / 3] * 3]
    if arm == "B":
        return [[0, 1, 0]]
    if arm == "C":
        return [[0, 0.6, 0.4] if net == 56 else [0.6, 0.2, 0.2]]
    n = {"S": 1, "G6": 2, "G21": 5, "G66": 10}[arm]
    return [
        [i / n, j / n, (n - i - j) / n] for i in range(n + 1) for j in range(n - i + 1)
    ]


def choose(z, w, layers, removed, q):
    scores = np.asarray(w, np.float32) @ z
    assert np.isfinite(scores).all()
    free = np.ones(len(scores), bool)
    free[list(removed)] = False
    for g in layers:
        start = g["start"]
        ix = np.flatnonzero(free[start : start + g["size"]]) + start
        if ix.size:
            free[ix[::-1][np.argmax(scores[ix[::-1]])]] = False
    order = np.argsort(scores, kind="stable")
    return tuple(sorted(order[free[order]][:q].tolist()))


@torch.no_grad()
def score(m, layers, count, values, opt, five=False):
    a = torch.zeros((7 if five else 5, count), device="cuda")
    wd = opt.param_groups[0]["weight_decay"]
    for g in layers:
        n = g["size"]
        ps = [m.get_parameter(k) for k in g["names"]]
        w = torch.cat([v.reshape(n, -1) for v in ps], 1)
        grad = torch.cat(
            [
                (
                    v.grad.add(v, alpha=wd) + opt.state[v]["momentum_buffer"] * 0.9
                ).reshape(n, -1)
                for v in ps
            ],
            1,
        )
        a[:, g["start"] : g["start"] + n] += torch.stack(
            [
                w.abs().sum(1),
                w.new_full((n,), w.shape[1]),
                sum(values[k] for k in g["acts"]),
                w.new_full((n,), len(g["acts"])),
                (w * grad).abs().sum(1),
                *([w.square().sum(1), grad.square().sum(1)] if five else []),
            ]
        )
    z = torch.stack([a[0] / a[1], (a[2] / a[3]).sqrt(), a[4]])
    if five:
        z = torch.stack([z[0], (a[5] / a[1]).sqrt(), z[1], a[6], z[2]])
    return (z / (z.norm(dim=1, keepdim=True) + 1e-8)).cpu().numpy()


@torch.no_grad()
def metrics(net, x, y, bs):
    net.eval()
    pred = torch.cat([net(b) for b in x.split(bs)])
    return {
        "top1": 100 * int((pred.argmax(1) == y).sum()) / len(y),
        "loss": float(cross_entropy(pred, y)),
    }


@torch.no_grad()
def probe(net, x, y):
    pred = torch.cat([net(b) for b in x.split(125)])
    return cross_entropy(pred, y, reduction="none").reshape(4, -1).mean(1).tolist()


def augment(x, y, ids, e, norm):
    gen = torch.Generator(device="cuda").manual_seed(SEED * 10000 + e)
    n = len(ids)
    order = ids[torch.randperm(n, device="cuda", generator=gen)]
    offset = torch.randint(9, (2, n, 1, 1), generator=gen, device="cuda")
    flip = torch.randint(2, (n, 1, 1), generator=gen, device="cuda").bool()
    col = torch.arange(32, device="cuda")
    pad = torch.nn.functional.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
    imgs = (
        pad[
            order[:, None, None],
            offset[0] + col[:, None],
            offset[1] + torch.where(flip, 31 - col, col),
        ]
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    return norm(imgs), y[order]


def hooks(m, layers, values):
    def capture(k):
        def hook(mod, inp, z):
            values[k] = z.detach().relu().square().mean((0, 2, 3))

        return hook

    return [
        m.get_submodule(k).register_forward_hook(capture(k))
        for g in layers
        for k in g["acts"]
    ]


@torch.no_grad()
def sizes(m, x):
    mac = []

    def add(layer, inp, out):
        mac.append(layer.weight.numel() * math.prod(out.shape[2:]))

    handles = [
        mod.register_forward_hook(add)
        for mod in m.modules()
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))
    ]
    m.eval()(x[:1])
    for h in handles:
        h.remove()
    return {"params": sum(v.numel() for v in m.parameters()), "macs": sum(mac)}


def main(depth, arm, smoke, paper=None, policy=None):
    from pretrain_origin import dataset

    start = tick()
    m, layers, count, sha, x, y, ids, norm = setup(depth, SEED)
    cfg = json.loads(Path(__file__).with_name(f"v11_{depth}.json").read_bytes())
    assert cfg["version"] == "1.1"
    bs = cfg["common"]["batch_size"]
    assert bs == (128 if depth == 56 else 64)
    val = ids["validation"]
    vx, vy = norm(x[val]), y[val]
    testbs = 128 if paper else cfg["evaluation"]["batch_size"]
    if smoke:
        tx, ty = vx[:250], vy[:250]
    else:
        data, labels = dataset(ten=depth == 56)
        tx = norm(
            torch.tensor(data, device="cuda").permute(0, 3, 1, 2).contiguous().float()
            / 255
        )
        ty = torch.tensor(labels, device="cuda")
    tr = torch.tensor(ids["train"], device="cuda")
    full = torch.arange(len(y), device="cuda")
    if smoke:
        tr, full = tr[: 3 * bs], full[: 3 * bs]
    else:
        assert len(tr) == 40000 and len(full) == 50000
    five = getattr(paper, "five", False)
    paper_prune = (
        paper is not None and not five and not getattr(paper, "natural", False)
    )
    if paper_prune:
        tr = full
        ids["train"] = tr.cpu().numpy()
    np.savez("ids.npz", **ids)
    warm, P, T = (1, 2, 1) if smoke else (5, 100, cfg["finetune"]["epochs"])
    total = count // 2 if not smoke else 2 * (6 if depth == 56 else 11)
    if paper:
        assert depth == 56
        cfg = paper.config(smoke)
        warm, P, T = cfg["warm"], cfg["periods"], cfg["finetune"]["epochs"]
        total = cfg["total"]
    steps = math.ceil(len(tr) / bs)
    if policy is None:
        weights = paper.banks[arm] if five else bank(depth, arm)
    else:
        weights = policy.weights(depth)
        cfg["search_panel"] = policy.description()
    quotas = (
        np.diff([(2 * j * total + P) // (2 * P) for j in range(P + 1)]).tolist()
        if P
        else []
    )
    wd = cfg["prune"]["weight_decay"]
    assert wd == (1e-4 if depth == 56 and not paper_prune else 5e-4)
    dense = metrics(m, tx, ty, testbs)
    if paper:
        paper.initial(m, dense, smoke)
    save(
        "meta.json",
        {
            "seed": SEED,
            "net": depth,
            "arm": arm,
            "smoke": smoke,
            "rev": os.environ["REV"],
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch": str(torch.__version__),
            "weights": weights,
            "config": cfg,
            "checkpoint": sha,
            "quotas": quotas,
            "layers": layers,
            "dense": dense,
            "initial": sizes(m, vx),
        },
    )
    opt = torch.optim.SGD(
        m.parameters(),
        lr=0.003 if paper_prune else 0.01,
        momentum=0.9,
        weight_decay=wd,
        foreach=True,
    )
    sched = (
        paper.schedule(opt, steps, warm, P)
        if paper_prune and P
        else torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, warm + P))
    )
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
                z = score(m, layers, count, vals, opt, five)
                t = tick()
                q = quotas[p]
                plans = [choose(z, w, layers, used, q) for w in weights]
                unique = list(dict.fromkeys(plans))
                after_gen = tick()
                virtual = copy.deepcopy(m).eval()

                # Each plan starts from the exact same parameters and BN state.
                def evaluate(plan, subset, virtual=virtual, p=p):
                    virtual.load_state_dict(m.state_dict())
                    mask(virtual, layers, plan)
                    ix = ids[subset][p % len(ids[subset])]
                    return probe(virtual, norm(x[ix]), y[ix])

                details = {}
                if policy is not None:
                    cost, ix, details = policy.search(
                        m, virtual, layers, plans, unique, p, ids, x, y, norm
                    )
                else:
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
                # Also evaluate the fixed reference and equal on the current trajectory.
                refs = (
                    {a: choose(z, w, layers, used, q) for a, w in paper.refs.items()}
                    if five
                    else {
                        a: choose(z, bank(depth, a)[0], layers, used, q)
                        for a in ["A", "B", "C"]
                    }
                )
                allplans = list(dict.fromkeys([*unique, *refs.values()]))
                diag = {k: evaluate(k, "diagnostic") for k in [(), *allplans]}
                if policy is not None:
                    refs["equal2"] = choose(z, [0, 0.5, 0.5], layers, used, q)
                    if refs["equal2"] not in diag:
                        allplans.append(refs["equal2"])
                        diag[refs["equal2"]] = evaluate(refs["equal2"], "diagnostic")
                if not cost:
                    cost[picked] = evaluate(picked, "search")
                diag_end = tick()
                assert (
                    choose(z, weights[ix], layers, used, q) == picked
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
                    "extra_fw": 4 * (1 + len(allplans) + (len(unique) == 1)),
                    "widths": [len(keep(g, used)) for g in layers],
                    **details,
                }
                del virtual, evaluate
            opt.step()
            if paper_prune:
                sched.step()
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
        if not paper_prune:
            sched.step()
        if epoch == warm - 1 or (p >= 0 and (p + 1) % 10 == 0):
            checkpoint(
                f"checkpoints/epoch_{epoch + 1}.pt",
                model=m.state_dict(),
                selected=sorted(used),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
            )
    if paper and not P:
        used = paper.restore(m, arm)
    assert len(used) == total
    net, widths = compact(m, layers, used)
    verified = check(m, net, vx, vy)
    pruned = metrics(net, tx, ty, testbs)
    if paper:
        paper.sizes(net, pruned, arm, smoke)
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
    if hasattr(paper, "continue_refit") and not paper.continue_refit():
        return
    opt = torch.optim.SGD(
        net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4, foreach=True
    )
    if paper:
        opt.param_groups[0]["lr"] = 0.03
        ft_sched = paper.schedule(opt, math.ceil(len(full) / bs), 0, T)
    best = -1
    history = []
    for e in range(1, T + 1):
        begin = tick()
        lr = (
            opt.param_groups[0]["lr"]
            if paper
            else next(
                lr for lo, hi, lr in cfg["finetune"]["lr_ranges"] if lo <= e <= hi
            )
        )
        opt.param_groups[0]["lr"] = lr
        net.train()
        xx, yy = augment(x, y, full, 1000 + e if paper else epoch + e, norm)
        losses = torch.zeros((), device="cuda")
        for xb, yb in zip(xx.split(bs), yy.split(bs)):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
            if paper:
                ft_sched.step()
            losses += loss.detach() * len(yb)
        if paper:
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
    Path("checkpoints").mkdir()
    Path("scores").mkdir()
    main(int(sys.argv[1]), sys.argv[2], len(sys.argv) > 3)
