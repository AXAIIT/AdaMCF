"""Dense frozen comparisons. One process per GPU, no optimizer."""

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "phase6/pools.json").read_bytes())
names = spec["pools"]["F"]
tags = {
    "Q5-O": [],
    "Q5-A": [],
    "Q4-A": [1],
    "Q4-B": [0],
    "Q3-A": [1, 3],
    "Q3-B": [0, 3],
    "Q2-A": [1, 3, 4],
    "Q1-A": [0, 1, 3, 4],
}
jobs = [(net, s) for s in [42, 0, 1, 2, 3] for net in [110, 56]]


def work(i):
    import torch

    sys.path.insert(0, str(ROOT / "phase5"))
    from pretrain_origin import base, dataset, model, root, sha, ten

    depth, seed = jobs[i]
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    small = depth == 56
    batch = 128 if small else 64
    blocks = 9 if small else 18
    ck = (
        ten.parent / "pretrain_resnet56_cifar10/model/resnet56-4bfd9763.th"
        if small
        else root / "experiments/adamcf_pretrain/public01/mit_compatible.pth"
    )
    assert sha(ck) == (
        "4bfd97631478d6b638d2764fd2baff3edb1d7d82252d54439343b6596b9b5367"
        if small
        else "b46e05872aceb7692da8e8787901d41d2e9eabdcfed7b3ac4c9da4960294dd86"
    )
    state = {
        k.removeprefix("module."): v
        for k, v in torch.load(ck, weights_only=True, map_location="cpu")[
            "state_dict"
        ].items()
    }
    m = model(ck.parent.parent if small else base, depth)
    # Legacy Option A checkpoint predates BN counters. Snapshot loaded buffers too.
    m.load_state_dict(state, strict=True)
    assert all(
        k.endswith("num_batches_tracked") for k in set(m.state_dict()) - set(state)
    )
    state = {k: v.clone() for k, v in m.state_dict().items()}
    m.cuda().eval()
    out = Path(f"{depth}_{seed}")
    out.mkdir(exist_ok=True)
    mu, std = (
        ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
        if small
        else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    )

    def normalize(b):
        return (b - b.new_tensor(mu)[None, :, None, None]) / b.new_tensor(std)[
            None, :, None, None
        ]

    def tensor(data):
        return (
            torch.as_tensor(data, device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 255
        )

    if seed == 42:
        tx, ty = dataset(ten=small)
        with torch.no_grad():
            pred = torch.cat(
                [m(normalize(b)) for b in tensor(tx).split(250 if small else 32)]
            )
            print(
                "dense",
                depth,
                int((pred.argmax(1) == torch.as_tensor(ty, device="cuda")).sum()),
                flush=True,
            )
    data, y = dataset(ten=small, train=True)
    rng = np.random.default_rng(42)
    classes = len(set(y))
    order = np.stack([rng.permutation(np.flatnonzero(y == k)) for k in range(classes)])
    tr, search, diag, _ = np.split(
        order, [40000 // classes, 45000 // classes, 47500 // classes], axis=1
    )
    col = [42, 0, 1, 2, 3].index(seed)
    train = np.random.default_rng(seed).permutation(tr.flatten())[:500]
    ids = np.concatenate(
        [
            train,
            np.split(search, 10, axis=1)[col].flatten(),
            np.split(diag, 5, axis=1)[col].flatten(),
        ]
    )
    assert len(set(ids)) == 1500
    x = tensor(data[ids])
    y = torch.tensor(y[ids], device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    offs = torch.randint(9, (2, batch, 1, 1), device="cuda", generator=gen)
    flip = torch.randint(2, (batch, 1, 1), device="cuda", generator=gen).bool()
    c = torch.arange(32, device="cuda")
    pad = torch.nn.functional.pad(x[:batch], (4, 4, 4, 4)).permute(0, 2, 3, 1)
    aug = normalize(
        pad[
            torch.arange(batch, device="cuda")[:, None, None],
            offs[0] + c[:, None],
            offs[1] + torch.where(flip, 31 - c, c),
        ]
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    x = normalize(x)
    # Option A relates centered channel slices across stages. Option B projections are independent.
    layers = []
    count = 0

    def layer(n, params, acts, start=None):
        nonlocal count
        if start is None:
            start = count
            count += n
        layers.append({"start": start, "size": n, "names": params, "acts": acts})

    for s, n in enumerate([16, 32, 64], 1):
        for j in range(blocks):
            k = f"layer{s}.{j}"
            layer(
                n,
                [k + t for t in [".conv1.weight", ".bn1.weight", ".bn1.bias"]],
                [k + ".bn1"],
            )
    internal = count
    for s, n in enumerate([16, 32, 64], 1):
        prefix = [f"layer{s}.{j}" for j in range(blocks)]
        pars = [
            k + t for k in prefix for t in [".conv2.weight", ".bn2.weight", ".bn2.bias"]
        ]
        if s == 1:
            pars += ["conv1.weight", "bn1.weight", "bn1.bias"]
        elif not small:
            pars += [
                prefix[0] + t
                for t in [
                    ".shortcut.0.weight",
                    ".shortcut.1.weight",
                    ".shortcut.1.bias",
                ]
            ]
        layer(n, pars, prefix, internal + (64 - n) // 2 if small else None)
    if small:
        count += 64
    params = dict(m.named_parameters())
    assert {k for g in layers for k in g["names"]} == {
        k for k in params if not k.startswith("linear.")
    }
    assert count == (1072 if small else 2128)
    bn = copy.deepcopy(m)
    for v in bn.modules():
        if isinstance(v, torch.nn.BatchNorm2d):
            v.training = True
            v.track_running_stats = False

    def capture(net, b, grad=False):
        vals = {}

        def hook(k):
            def record(mod, inp, z):
                vals[k] = z.detach().relu().square().mean((0, 2, 3))

            return record

        handles = [
            net.get_submodule(k).register_forward_hook(hook(k))
            for g in layers
            for k in g["acts"]
        ]
        with torch.set_grad_enabled(grad):
            logits = net(b)
            if grad:
                par = dict(net.named_parameters())
                grads = dict(
                    zip(
                        par,
                        torch.autograd.grad(
                            torch.nn.functional.cross_entropy(logits, y[:batch]),
                            tuple(par.values()),
                        ),
                    )
                )
        for h in handles:
            h.remove()
        a = torch.zeros(count, device="cuda")
        num = torch.zeros_like(a)
        for g in layers:
            sl = slice(g["start"], g["start"] + g["size"])
            a[sl] += sum(vals[k] for k in g["acts"])
            num[sl] += len(g["acts"])
        return a / num, grads if grad else None, logits.detach()

    reuse, grads, logits = capture(bn, aug, True)
    with torch.no_grad():
        assert torch.equal(logits, bn(aug))
        act = {
            "Reuse": reuse,
            "Aug": capture(m, aug)[0],
            "Clean": capture(m, x[:batch])[0],
            "Cal500": (capture(m, x[:250])[0] + capture(m, x[250:500])[0]) / 2,
        }
        for net in [m, bn]:
            assert all(
                torch.equal(v.cpu(), state[k]) for k, v in net.state_dict().items()
            ) and all(v.grad is None for v in net.parameters())
        stats = torch.zeros((6, count), device="cuda")
        for g in layers:
            n = g["size"]
            sl = slice(g["start"], g["start"] + n)
            w = torch.cat([params[k].view(n, -1) for k in g["names"]], 1)
            v = (
                torch.cat([grads[k].reshape(n, -1) for k in g["names"]], 1)
                + (1e-4 if small else 5e-4) * w
            )
            stats[:, sl] += torch.stack(
                [
                    w.abs().sum(1),
                    w.square().sum(1),
                    (w * v).sum(1),
                    v.square().sum(1),
                    (w * v).abs().sum(1),
                    w.new_full((n,), w.shape[1]),
                ]
            )
        l, r, d, f, h, n = stats
        raw = torch.stack(
            [
                l / n,
                (r / n).sqrt(),
                (1 - d / (r.sqrt() + 1e-8) / (f.sqrt() + 1e-8)) / 2,
                f,
                h,
                *[a.sqrt() for a in act.values()],
            ]
        )
        z = (raw / (raw.norm(dim=1, keepdim=True) + 1e-8)).cpu().numpy()
        assert np.isfinite(z).all()
        np.savez_compressed(
            out / "scores.npz",
            z=z,
            ids=ids,
            offsets=offs.cpu().numpy(),
            flip=flip.cpu().numpy(),
        )
        budgets = [
            6 if small else 11,
            round(0.05 * count),
            round(0.10 * count),
            round(0.20 * count),
        ]
        cache = {}
        plans = []
        for tag, omit in tags.items():
            for src in ["Cos"] if tag == "Q5-O" else list(act):
                mat = z[:5].copy()
                if src != "Cos":
                    mat[2] = z[5 + list(act).index(src)]
                for name in names:
                    w = np.array(spec["bank"][name], np.float32)
                    w[omit] = 0
                    if not w.sum():
                        continue
                    w /= w.sum()
                    scores = w @ mat
                    eligible = np.ones(count, bool)
                    for g in layers:
                        a, b = g["start"], g["start"] + g["size"]
                        if eligible[a:b].all():
                            eligible[b - 1 - np.argmax(scores[a:b][::-1])] = False
                    ids0 = np.argsort(scores, kind="stable")
                    ids0 = ids0[eligible[ids0]]
                    for q in budgets:
                        k = tuple(sorted(ids0[:q].tolist()))
                        cache.setdefault(k, len(cache))
                        plans.append([tag, src, name, q, cache[k]])
        frozen = copy.deepcopy(m)
        fp = dict(frozen.named_parameters())
        gate = torch.ones(count, device="cuda")
        inp = torch.zeros((250, 3, 32, 32), device="cuda")

        def infer():
            for g in layers:
                scale = gate[g["start"] : g["start"] + g["size"]]
                for k in g["names"]:
                    fp[k].copy_(params[k] * scale.view(-1, *([1] * (fp[k].ndim - 1))))
            return frozen(inp)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                infer()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            pred = infer()

        def evaluate(k):
            gate.fill_(1)
            if k:
                gate[list(k)] = 0
            res = []
            for b in x[500:].split(250):
                inp.copy_(b)
                graph.replay()
                res.append(pred.clone())
            logits = torch.cat(res)
            ce = torch.nn.functional.cross_entropy(logits, y[500:], reduction="none")
            acc = 100 * (logits.argmax(1) == y[500:]).float()
            return torch.stack([ce, acc]).reshape(2, 8, 125).mean(2).cpu().numpy()

        baseline = evaluate(())
        print(depth, seed, len(plans), len(cache), flush=True)
        prior = (
            Path(
                "/workspace/OTOv2_v2/experiments/adamcf_phase9/69115c07071183d47530a1244baf5e8b98e673ea/run"
            )
            / out
        )
        saved = {}
        if (prior / "data.json").exists():
            h = json.loads((prior / "data.json").read_bytes())
            with np.load(prior / "scores.npz") as prev:
                assert np.array_equal(prev["ids"], ids) and np.allclose(prev["z"], z)
            assert np.allclose(h["baseline"], baseline) and h["checkpoint"] == sha(ck)
            saved = {tuple(k): v for k, v in zip(h["sets"], h["metrics"])}
            assert set(saved) <= set(cache)
        metrics = np.stack([saved[k] if k in saved else evaluate(k) for k in cache])
        assert np.isfinite(metrics).all()
        for key in [
            next(iter(cache)),
            max(cache, key=lambda k: sum(v >= internal for v in k)),
        ]:
            check = copy.deepcopy(m)
            for g in layers:
                local = [
                    v - g["start"]
                    for v in key
                    if g["start"] <= v < g["start"] + g["size"]
                ]
                for k in g["names"]:
                    check.get_parameter(k)[local] = 0
            logits = torch.cat([check(b) for b in x[500:].split(250)])
            ce = (
                torch.nn.functional.cross_entropy(logits, y[500:], reduction="none")
                .reshape(8, 125)
                .mean(1)
            )
            assert np.allclose(ce.cpu().numpy(), metrics[cache[key], 0], atol=1e-4)
        assert np.array_equal(baseline, evaluate(()))
        assert all(torch.equal(v.cpu(), state[k]) for k, v in m.state_dict().items())
        result = {
            "depth": depth,
            "seed": seed,
            "batch": batch,
            "checkpoint": sha(ck),
            "budgets": budgets,
            "layers": layers,
            "internal": internal,
            "count": count,
            "baseline": baseline.tolist(),
            "plans": plans,
            "sets": list(cache),
            "metrics": metrics.tolist(),
        }
        (out / "data.json").write_text(json.dumps(result, allow_nan=False))
        print("PASSED", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        work(int(sys.argv[1]))
    else:
        import concurrent.futures
        import queue

        q = queue.Queue()
        for i in [0, 2, 4, 1, 6, 8, 3, 5, 7, 9]:
            q.put(i)

        def worker(gpu):
            while True:
                try:
                    i = q.get_nowait()
                except queue.Empty:
                    return
                with open(f"job{i}.log", "w") as h:
                    subprocess.run(
                        [sys.executable, "-u", __file__, str(i)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                        stdout=h,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                print(time.time(), jobs[i], gpu, flush=True)

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
        Path("PASSED").touch()
