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
        values = {}
        handles = []

        def capture(key):
            def hook(mod, inp, z):
                v = z.detach().relu().square().mean((0, 2, 3))
                values[key] = values.get(key, 0) + v / 2

            return hook

        for k, v in m.named_modules():
            if k.endswith(".bn1") or (k.startswith("layer") and k.count(".") == 1):
                handles.append(v.register_forward_hook(capture(k)))
        assert len(handles) == 108
        for b in x[:500].split(250):
            m(b)
        for h in handles:
            h.remove()
        acts = []
        for g in layers:
            if len(g["names"]) == 3:
                ks = [next(k[:-7] for k in g["names"] if k.endswith("bn1.weight"))]
            else:
                ks = [f"layer{int(np.log2(g['size'])) - 3}.{i}" for i in range(18)]
            acts.append(torch.stack([values[k] for k in ks]).mean(0).sqrt())
        act = torch.cat(acts).cpu().numpy()
        assert act.shape == (2128,) and np.isfinite(act).all()
        act = act / (np.linalg.norm(act) + 1e-8)
        np.savez_compressed(dest / "scores.npz", raw=raw, act=act, used=used, ids=ids)
        plans = {}
        cache = {}
        replay = 0
        for tag in ["Q5", "Q4", "Act", "noL1", "noRMS"]:
            mat = raw.copy()
            omit = {"Q4": 2, "noL1": 0, "noRMS": 1}.get(tag)
            if tag == "Act":
                mat[2] = act
            for name in names:
                w = np.array(spec["bank"][name], np.float32)
                if omit is not None:
                    w[omit] = 0
                if not w.sum():
                    continue
                w /= w.sum()
                scores = sum(mat[j] * float(z) for j, z in enumerate(w))
                sel = tuple(sorted(ft.select(scores, groups, used, q, 1).selected))
                assert len(sel) == q
                if tag == "Q5":
                    replay += int(list(sel) == old["sets"][old["choices"][name]]["ids"])
                cache.setdefault(sel, len(cache))
                plans[tag + "/" + name] = cache[sel]
        assert replay >= 56, replay
        frozen = copy.deepcopy(m)
        infer = ft.masked_forward(frozen)

        def get(plan):
            a = infer(plan, x[500:], y[500:])
            assert np.isfinite(a).all()
            return a.tolist()

        dense = get([])
        outcomes = [{"ids": k, "metrics": get(k)} for k in cache]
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
