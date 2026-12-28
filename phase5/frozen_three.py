"""Compare P0-P2 one-shot candidates. No optimizer, train-mode BN or parameter update."""

import itertools
import json
import sys
import time

import numpy as np
import torch
from pretrain_origin import base, dataset, model, paths, root, sha
from selection import select

exp = root / "experiments"
public = exp / "adamcf_pretrain/public01"
ref = next(exp.glob("adamcf_phase5/runs/2026*/search/101/E"))
files = [paths["best"], public / "mit_compatible.pth", public / "img_compatible.pth"]
hashes = [
    "29f2bc620445821855de5ba9ef920570a891191992a683babc05d84a7b669fb9",
    "b46e05872aceb7692da8e8787901d41d2e9eabdcfed7b3ac4c9da4960294dd86",
    "ac1b3f12dfc149e41e75635c0be8978bdb07d8273640279f717e69ff7cbfffea",
]
with open(ref / "diagnostics/zo.jsonl") as f:
    layers = json.loads(next(f))["layers"]
groups = [{"global_start_idx": g["start"], "num_groups": g["size"]} for g in layers]
cuts = np.array([g["start"] for g in layers])
length = np.array([g["size"] for g in layers])
assert len(groups) == 57 and sum(length) == 2128
keys = ["L1", "RMS", "Cos", "Fisher", "GW"]
budgets = [11, 53, 106, 213, 426]


def normalized(x):
    return x / (
        np.sqrt(np.sum(x * x, axis=1, keepdims=True, dtype=np.float64) + 1e-8) + 1e-8
    )


def build(m, x, y):
    params = dict(m.named_parameters())
    grads = dict(
        zip(
            params,
            torch.autograd.grad(
                torch.nn.functional.cross_entropy(m(x), y), tuple(params.values())
            ),
        )
    )
    assert all(p.grad is None for p in params.values())
    arrays = []
    ns = []
    for g in layers:
        n = g["size"]
        names = g["names"]
        w = torch.cat([params[k].detach().reshape(n, -1) for k in names], 1)
        v = torch.cat([grads[k].reshape(n, -1) for k in names], 1) + 1e-4 * w
        ns.extend([w.shape[1]] * n)
        cos = (v * w).sum(1) / (w.norm(dim=1) + 1e-8) / (v.norm(dim=1) + 1e-8)
        arrays.append(
            torch.stack(
                [
                    w.abs().sum(1) / (w.shape[1] + 1e-6),
                    w.square().mean(1).sqrt(),
                    (1 - cos) / 2,
                    v.square().sum(1),
                    (w * v).abs().sum(1),
                ]
            )
        )
    return torch.cat(arrays, 1).cpu().numpy(), np.array(ns)


def generate(raw, n):
    x = normalized(raw)
    a = np.full(5, 0.2)
    eye = np.eye(5)
    yield "equal", x, a
    for i, key in enumerate(keys):
        yield key, x, eye[i]
        yield "omit_" + key, x, (1 - eye[i]) / 4
    for eps in [0.03, 0.10]:
        for i in range(5):
            for sign in [1, -1]:
                w = a + sign * eps * eye[i]
                yield f"local{round(eps * 100)}_{i}_{sign}", x, w / w.sum()
    for i, w in enumerate(np.random.default_rng(4821).dirichlet(np.ones(5), 32)):
        yield f"random{i}", x, w
    for tag, idx in [("F", [3]), ("G", [4]), ("FG", [3, 4])]:
        for beta in [0.25, 0.5, 1.0]:
            v = raw.copy()
            v[idx] = v[idx] / (n.astype(float) ** beta)
            yield tag + str(beta), normalized(v), a


def inputs():
    data, labels = dataset(train=True)
    splits = np.load(ref / "ids.npz")
    assert len(np.unique(np.concatenate(list(splits.values())))) == 50000
    perm = {
        k: np.random.default_rng(362 + i).permutation(splits[k])
        for i, k in enumerate(["train", "search", "diagnostic"])
    }
    for seed in range(101, 106):
        i = seed - 101
        ids = np.concatenate(
            [
                perm["train"][128 * i : 128 * (i + 1)],
                perm["search"][500 * i : 500 * (i + 1)],
                perm["diagnostic"][500 * i : 500 * (i + 1)],
                splits["validation"],
            ]
        )
        assert len(ids) == len(np.unique(ids)) == 3628
        yield (
            seed,
            ids,
            torch.as_tensor(data[ids], device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 255,
            torch.as_tensor(labels[ids], device="cuda"),
        )


def masked_forward(m):
    original = {k: p.detach().clone() for k, p in m.named_parameters()}
    params = dict(m.named_parameters())
    idx = torch.ones(2128, device="cuda")
    inp = torch.empty((250, 3, 32, 32), device="cuda")

    def infer():
        for g in layers:
            gate = idx[g["start"] : g["start"] + g["size"]]
            for k in g["names"]:
                params[k].copy_(
                    original[k] * gate.view(-1, *([1] * (params[k].ndim - 1)))
                )
        return m(inp)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        inp.zero_()
        for _ in range(3):
            infer()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        pred = infer()

    def evaluate(plan, x, y, keep_alive=(original, params, m)):
        idx.fill_(1)
        if plan:
            idx[list(plan)] = 0
        out = []
        for b in x.split(250):
            inp.copy_(b)
            graph.replay()
            out.append(pred.clone())
        logits = torch.cat(out)
        loss = torch.nn.functional.cross_entropy(logits, y, reduction="none")
        acc = (logits.argmax(1) == y).float() * 100
        return torch.stack([loss, acc]).reshape(2, -1, 125).mean(2).cpu().numpy()

    return evaluate


def main(worker):
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    samples = list(inputs())
    jobs = list(itertools.product(range(3), range(5)))
    for j in range(3):
        assert sha(files[j]) == hashes[j]
        m = model(base, 110)
        original = torch.load(files[j], map_location="cpu", weights_only=True)[
            "state_dict"
        ]
        m.load_state_dict(original, strict=True)
        m.cuda().eval()
        means, stds = (
            ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
            if j == 2
            else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        )
        mean, std = [
            torch.tensor(v, device="cuda")[None, :, None, None] for v in (means, stds)
        ]
        import copy

        frozen = copy.deepcopy(m)
        with torch.no_grad():
            evaluate = masked_forward(frozen)
        for i, (seed, ids, images, targets) in enumerate(samples):
            if (j, i) not in jobs[worker::4]:
                continue
            tag = f"P{j}_{seed}"
            tick = time.monotonic()
            x = (images - mean) / std
            raw, n = build(m, x[:128], targets[:128])
            np.savez(tag + ".npz", raw=raw, n=n, ids=ids)
            with torch.no_grad(), open(tag + ".jsonl", "x") as f:
                x = x[128:]
                y = targets[128:]

                def check(plan, evaluate=evaluate, x=x, y=y):
                    z = evaluate(plan, x, y)
                    assert np.isfinite(z).all()
                    return {
                        "search": z[0, :4].tolist(),
                        "diag": z[0, 4:8].tolist(),
                        "val": z[0, 8:].tolist(),
                        "acc": z[1, 8:].tolist(),
                    }

                base_res = check([])

                def verify_direct(plan, res, m=m, x=x, y=y, original=original, tag=tag):
                    for group in layers:
                        start = group["start"]
                        local = [
                            k - start
                            for k in plan
                            if start <= k < start + group["size"]
                        ]
                        if local:
                            for name in group["names"]:
                                m.get_parameter(name)[local] = 0
                    logits = torch.cat([m(v) for v in x.split(250)])
                    losses = (
                        torch.nn.functional.cross_entropy(logits, y, reduction="none")
                        .reshape(-1, 125)
                        .mean(1)
                    )
                    print(
                        "check",
                        tag,
                        len(plan),
                        float(
                            np.max(
                                abs(
                                    losses.cpu().numpy()
                                    - np.array(res["search"] + res["diag"] + res["val"])
                                )
                            )
                        ),
                        flush=True,
                    )
                    assert np.allclose(
                        losses.cpu().numpy(),
                        res["search"] + res["diag"] + res["val"],
                        atol=1e-5,
                    )
                    m.load_state_dict(original)

                verify_direct([], base_res)
                f.write(json.dumps(dict(rule="base", **base_res)) + "\n")
                for budget in budgets:
                    pool = {}
                    for rule, X, w in generate(raw, n):
                        score = np.sum(X * w[:, None], axis=0).astype(np.float32)
                        plan = tuple(
                            sorted(select(score, groups, [], budget, 1).selected)
                        )
                        assert len(plan) == budget
                        if plan not in pool:
                            pool[plan] = check(plan)
                            if rule == "equal" and budget == 213:
                                verify_direct(plan, pool[plan])
                        f.write(
                            json.dumps(
                                dict(
                                    budget=budget,
                                    rule=rule,
                                    alpha=w.tolist(),
                                    plan=plan,
                                    **pool[plan],
                                )
                            )
                            + "\n"
                        )
                    f.flush()
                    print(
                        tag,
                        budget,
                        len(pool),
                        round(time.monotonic() - tick, 1),
                        flush=True,
                    )
                assert check([]) == base_res
                for net in (m, frozen):
                    assert all(
                        torch.equal(v.cpu(), original[k])
                        for k, v in net.state_dict().items()
                    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
