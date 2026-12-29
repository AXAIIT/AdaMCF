"""Run four inference-only shards in a new directory on the OTO host."""

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runs = Path("/workspace/OTOv2_v2/experiments/adamcf_phase6/runs")
protocol = json.loads((runs / "p2_repeat_acf71bc/protocol.json").read_bytes())
spec = protocol["pools"]
names = spec["pools"]["F"]
assert spec == json.loads((ROOT / "phase6/pools.json").read_bytes())
keys = [
    "l1_avg_magnitude",
    "rms_magnitude",
    "cosine_similarity",
    "fisher",
    "grad_weight_product",
]
jobs = [(s, p) for p in range(0, 100, 10) for s in range(101, 106)]


def shard(worker):
    import torch

    sys.path[:0] = [str(ROOT / "phase5"), str(ROOT / "only_train_once/optimizer")]
    import frozen_three as ft
    from pretrain_origin import base, dataset, model, sha

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    data, labels = dataset(train=True)

    @torch.no_grad()
    def evaluate(seed, p):
        tick = time.monotonic()
        d = (
            runs
            / ("p2_101_dd8daf9" if seed == 101 else "p2_repeat_acf71bc")
            / "full"
            / str(seed)
            / "F"
        )
        dest = Path(f"{seed}_{p:02d}")
        if (dest / "ok").exists():
            return
        dest.mkdir(exist_ok=True)
        meta = json.loads((d / "meta.json").read_bytes())
        assert sha(base / "model/model.py") == meta["model_source"]
        ck = d / f"checkpoints/epoch_{5 + p}.pt"
        state = torch.load(ck, map_location="cpu", weights_only=True)
        m = model(base, 110)
        m.load_state_dict(state["model"], strict=True)
        m.cuda().eval()
        log = list(
            map(json.loads, (d / "diagnostics/zo.jsonl").read_bytes().splitlines())
        )
        layers = log[0]["layers"]
        ft.layers = layers
        groups = [
            {"global_start_idx": g["start"], "num_groups": g["size"]} for g in layers
        ]
        q = meta["quotas"][p]
        old = [x for x in log if x["event"] == "decision"][p]
        file = sorted((d / "diagnostics/scores").glob("*.npz"))[p]
        with np.load(file) as a:
            raw = np.stack([a[k] for k in keys])
            used = a["used"].tolist()
        assert (
            sorted(used) == sorted(state["selected"])
            and len(used) == (p * 1064 + 50) // 100
        )
        with np.load(d / "ids.npz") as a:
            offset = p // 10
            ids = np.concatenate(
                [
                    a["train"][500 * offset : 500 * (offset + 1)],
                    a["search"][500 * offset : 500 * (offset + 1)],
                    a["diagnostic"][500 * (offset % 5) : 500 * (offset % 5 + 1)],
                ]
            )
        assert len(np.unique(ids)) == 1500
        x = (
            torch.as_tensor(data[ids], device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 255
        )
        x = (
            x - torch.tensor(meta["mean"], device="cuda")[None, :, None, None]
        ) / torch.tensor(meta["std"], device="cuda")[None, :, None, None]
        y = torch.as_tensor(labels[ids], device="cuda")
        prior = (
            runs.parents[1]
            / "adamcf_phase7/7ee560ba48d15c3cd170a4dac58d452cd3468438/run"
            / dest
        )
        hist = json.loads((prior / "data.json").read_bytes())
        assert sha(ck) == hist["checkpoint"] and sha(file) == hist["score_file"]
        with np.load(prior / "scores.npz") as z:
            assert np.array_equal(z["ids"], ids)
            act500 = z["act"]
        # Rebuild the original epoch's first minibatch, without training.
        gen = torch.Generator(device="cuda").manual_seed(seed * 10000 + 5 + p)
        order = torch.randperm(40000, device="cuda", generator=gen)[:128]
        offsets = torch.randint(9, (2, 40000, 1, 1), device="cuda", generator=gen)[
            :, :128
        ]
        flip = torch.randint(2, (40000, 1, 1), device="cuda", generator=gen)[
            :128
        ].bool()
        with np.load(d / "ids.npz") as split:
            replay_ids = split["train"][order.cpu().numpy()]
        assert not np.intersect1d(replay_ids, ids[500:]).size
        batch = (
            torch.as_tensor(data[replay_ids], device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 255
        )
        pad = torch.nn.functional.pad(batch, (4, 4, 4, 4)).permute(0, 2, 3, 1)
        col = torch.arange(32, device="cuda")
        crop = (
            pad[
                torch.arange(128, device="cuda")[:, None, None],
                offsets[0] + col[:, None],
                offsets[1] + torch.where(flip, 31 - col, col),
            ]
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        crop = (
            crop - torch.tensor(meta["mean"], device="cuda")[None, :, None, None]
        ) / torch.tensor(meta["std"], device="cuda")[None, :, None, None]

        def norm(v):
            a = v.detach().cpu().numpy()
            assert np.isfinite(a).all() and a.shape == (2128,)
            return a / (np.linalg.norm(a) + 1e-8)

        def capture(net, b, taylor=False):
            values = {}
            handles = []

            def hook(k):
                def store(mod, inp, z):
                    values[k] = z if taylor else z.relu().square().mean((0, 2, 3))

                return store

            for k, v in net.named_modules():
                if k.endswith(".bn1") or (k.startswith("layer") and k.count(".") == 1):
                    handles.append(v.register_forward_hook(hook(k)))
            assert len(handles) == 108
            with torch.set_grad_enabled(taylor):
                out = net(b)
                if taylor:
                    loss = torch.nn.functional.cross_entropy(out, y[: len(b)])
                    grads = torch.autograd.grad(loss, list(values.values()))
                    values = {
                        k: (z * g).sum((0, 2, 3)).abs()
                        for (k, z), g in zip(values.items(), grads)
                    }
            for h in handles:
                h.remove()
            stats = []
            for g in layers:
                if len(g["names"]) == 3:
                    ks = [next(k[:-7] for k in g["names"] if k.endswith("bn1.weight"))]
                else:
                    ks = [f"layer{int(np.log2(g['size'])) - 3}.{j}" for j in range(18)]
                v = torch.stack([values[k] for k in ks]).mean(0)
                stats.append(v if taylor else v.sqrt())
            return norm(torch.cat(stats)), out.detach()

        bn = copy.deepcopy(m)
        for mod in bn.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.training = True
                mod.track_running_stats = False
        acts = {
            "A500": act500,
            "A128": capture(m, x[:128])[0],
            "A32": capture(m, x[:32])[0],
            "Aug": capture(m, crop)[0],
            "Taylor": capture(m, x[:128].detach().requires_grad_(), True)[0],
            "Cos": raw[2],
        }
        acts["Reuse"], out = capture(bn, crop)
        assert torch.equal(out, bn(crop))
        assert all(
            torch.equal(v.cpu(), state["model"][k]) for k, v in bn.state_dict().items()
        )
        redundant = []
        for g in layers:
            n = g["size"]
            w = torch.cat(
                [
                    m.get_parameter(k).reshape(n, -1)
                    for k in g["names"]
                    if m.get_parameter(k).ndim == 4
                ],
                1,
            )
            w = torch.nn.functional.normalize(w)
            score = (w @ w.T).abs().fill_diagonal_(0)
            inactive = [
                j - g["start"] for j in used if g["start"] <= j < g["start"] + n
            ]
            score[:, inactive] = 0
            redundant.append(1 - score.max(1).values)
        acts["Red"] = norm(torch.cat(redundant))
        assert all(p.grad is None for p in m.parameters())
        np.savez_compressed(
            dest / "scores.npz",
            raw=raw,
            used=np.array(used, int),
            ids=ids,
            replay_ids=replay_ids,
            **acts,
        )
        plans = {}
        cache = {}
        replay = 0
        for variant, act in acts.items():
            mat = raw.copy()
            mat[2] = act
            variants = {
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
            for tag, omit in variants.items():
                if variant in ("Cos", "Red", "Taylor", "Aug") and tag != "Q5":
                    continue
                for name in names:
                    if tag != "Q5" and name in names[1:21]:
                        continue
                    w = np.array(spec["bank"][name], np.float32)
                    w[omit] = 0
                    if not w.sum():
                        continue
                    w /= w.sum()
                    scores = sum(mat[j] * float(z) for j, z in enumerate(w))
                    sel = tuple(sorted(ft.select(scores, groups, used, q, 1).selected))
                    assert len(sel) == q
                    if variant == "Cos":
                        replay += int(
                            list(sel) == old["sets"][old["choices"][name]]["ids"]
                        )
                    cache.setdefault(sel, len(cache))
                    plans[variant + "/" + tag + "/" + name] = cache[sel]
        assert replay == 58
        frozen = copy.deepcopy(m)
        infer = ft.masked_forward(frozen)

        def get(plan):
            a = infer(plan, x[500:], y[500:])
            assert np.isfinite(a).all()
            return a.tolist()

        dense = get([])
        prev_dir = (
            Path(
                "/workspace/OTOv2_v2/experiments/adamcf_phase8/9002464642380f17924ee46489aa29f78fa4a537/run"
            )
            / dest
        )
        hist = json.loads((prev_dir / "data.json").read_bytes())
        assert sha(ck) == hist["checkpoint"] and sha(file) == hist["score_file"]
        with np.load(prev_dir / "scores.npz") as prior_data:
            assert np.array_equal(prior_data["ids"], ids)
            for k, value in acts.items():
                assert np.allclose(value, prior_data[k])
        for k, j in hist["plans"].items():
            assert list(cache)[plans[k]] == tuple(hist["results"][j]["ids"])
        previous = {tuple(z["ids"]): z["metrics"] for z in hist["results"]}
        assert np.allclose(dense, hist["baseline"], atol=1e-5)
        outcomes = [
            {
                "ids": k,
                "metrics": previous[k] if k in previous else get(k),
                "cached": k in previous,
            }
            for k in cache
        ]
        # Independent eager mask check and restore private copy.
        gate = next(iter(cache))
        check = copy.deepcopy(m)
        for g in layers:
            local = [
                i - g["start"] for i in gate if g["start"] <= i < g["start"] + g["size"]
            ]
            for key in g["names"]:
                check.get_parameter(key)[local] = 0
        logits = torch.cat([check(b) for b in x[500:].split(250)])
        ce = (
            torch.nn.functional.cross_entropy(logits, y[500:], reduction="none")
            .reshape(8, 125)
            .mean(1)
        )
        assert np.allclose(ce.cpu().numpy(), outcomes[0]["metrics"][0], atol=1e-4)
        assert np.allclose(get([]), dense, atol=1e-6)
        assert all(
            torch.equal(v.cpu(), state["model"][k]) for k, v in m.state_dict().items()
        )
        result = {
            "seed": seed,
            "period": p,
            "quota": q,
            "baseline": dense,
            "plans": plans,
            "results": outcomes,
            "replay": replay,
            "checkpoint": sha(ck),
            "score_file": sha(file),
            "seconds": time.monotonic() - tick,
            "layers": layers,
        }
        (dest / "data.json").write_text(json.dumps(result, allow_nan=False))
        (dest / "ok").touch()
        print(seed, p, replay, len(cache), result["seconds"], flush=True)

    for s, p in jobs[worker::4]:
        evaluate(s, p)


def launch():
    tasks = []
    for i in range(4):
        with open(f"gpu{i}.log", "w") as stream:
            tasks.append(
                subprocess.Popen(
                    [sys.executable, "-u", __file__, str(i)],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
                )
            )
    while True:
        codes = [t.poll() for t in tasks]
        n = len(list(Path().glob("*/ok")))
        print(time.time(), n, codes, flush=True)
        if all(c is not None for c in codes):
            break
        time.sleep(10)
    assert n == 50 and not any(codes)
    Path("PASSED").touch()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch()
    else:
        shard(int(sys.argv[1]))
