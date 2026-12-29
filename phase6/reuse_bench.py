"""GPU wall time of frozen BN-batch forward with and without statistics."""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase5"))
from pretrain_origin import base, dataset, model

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
data, _ = dataset(train=True)
root = Path(
    "/workspace/OTOv2_v2/experiments/adamcf_phase6/runs/p2_101_dd8daf9/full/101/F"
)


@torch.no_grad()
def bench(p):
    ck = torch.load(
        root / f"checkpoints/epoch_{5 + p}.pt", map_location="cpu", weights_only=True
    )
    m = model(base, 110)
    m.load_state_dict(ck["model"])
    m.cuda().eval()
    bn = copy.deepcopy(m)
    for v in bn.modules():
        if isinstance(v, torch.nn.BatchNorm2d):
            v.training = True
            v.track_running_stats = False
    a = np.load(f"101_{p:02d}/scores.npz")
    x = (
        torch.as_tensor(data[a["ids"][:500]], device="cuda")
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 255
    )
    x = (
        x - x.new_tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]
    ) / x.new_tensor([0.2023, 0.1994, 0.201])[None, :, None, None]
    groups = json.loads(Path(f"101_{p:02d}/data.json").read_bytes())["layers"]
    ks = []
    for g in groups:
        if len(g["names"]) == 3:
            ks.append([next(k[:-7] for k in g["names"] if k.endswith("bn1.weight"))])
        else:
            ks.append([f"layer{int(np.log2(g['size'])) - 3}.{i}" for i in range(18)])

    def run(label, n):
        b = bn if label in ("base", "reuse") else m
        count = {
            "base": 128,
            "reuse": 128,
            "extra32": 32,
            "extra128": 128,
            "extra500": 500,
        }[label]
        blocks = x[:count].split(250)
        handles = []
        values = {}

        def add(k):
            def hook(mod, inp, z):
                v = z.relu().square().mean((0, 2, 3))
                values[k] = values.get(k, 0) + v / len(blocks)

            return hook

        if label != "base":
            for k, v in b.named_modules():
                if k.endswith(".bn1") or (k.startswith("layer") and k.count(".") == 1):
                    handles.append(v.register_forward_hook(add(k)))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n):
            values.clear()
            for bx in blocks:
                out = b(bx)
            if label != "base":
                act = torch.cat(
                    [
                        torch.stack([values[k] for k in group]).mean(0).sqrt()
                        for group in ks
                    ]
                )
                act = act / (act.norm() + 1e-8)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000 / n
        for h in handles:
            h.remove()
        return elapsed, out

    rng = np.random.default_rng(42)
    for rep in range(-1, 7):
        stats = {}
        outs = {}
        for k in rng.permutation(["base", "reuse", "extra32", "extra128", "extra500"]):
            stats[k], outs[k] = run(k, 5)
        assert torch.equal(outs["base"], outs["reuse"])
        if rep >= 0:
            print(json.dumps(dict(period=p + 1, rep=rep, **stats)), flush=True)
    assert all(torch.equal(v.cpu(), ck["model"][k]) for k, v in bn.state_dict().items())


for step in [0, 50, 90]:
    bench(step)
