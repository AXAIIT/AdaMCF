"""Frozen, validation-only evaluation. Run one shard per GPU in a fresh results directory."""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR100

root = Path("/workspace/OTOv2_v2")
sys.path.insert(0, str(root / "test/Ablation/resnet110_cifar100"))
from model.model import resnet110

exp = root / "experiments"
dirs = [
    exp / "adamcf_phase4/runs/20261227T033045Z_rms_d3b8d00/rms",
    exp / "adamcf_phase5/runs/20261227T161609Z_direct_a671a25/search",
]
torch.set_num_threads(2)


def lines(path):
    return [json.loads(v) for v in path.read_text().splitlines()]


def norm(x):
    return x / (np.sqrt(np.square(x).sum() + 1e-8) + 1e-8)


@torch.inference_mode()
def main(shard):
    ds = CIFAR100("/workspace/data/cifar100", train=True, download=False)
    ids = np.load(dirs[0] / "101/C/ids.npz")["validation"]
    assert len(ids) == 2500
    x = (
        torch.as_tensor(ds.data[ids], device="cuda")
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 255
    )
    x = (
        x - torch.tensor([0.5071, 0.4867, 0.4408], device="cuda")[None, :, None, None]
    ) / torch.tensor([0.2675, 0.2565, 0.2761], device="cuda")[None, :, None, None]
    y = torch.as_tensor(np.asarray(ds.targets)[ids], device="cuda")
    m = resnet110(num_classes=100).cuda().eval()
    params = dict(m.named_parameters())
    with open(f"probe_{shard}.csv", "x", newline="") as f:
        writer = None
        for s, a in list(itertools.product(range(101, 106), "CDEFGH"))[shard::4]:
            d = dirs[int(a not in "CD")] / str(s) / a
            assert np.array_equal(ids, np.load(d / "ids.npz")["validation"])
            hist = lines(d / "epochs.jsonl")
            logs = lines(d / "diagnostics/zo.jsonl")
            layers = logs[0]["layers"]
            group = {
                i: (g["names"], i - g["start"])
                for g in layers
                for i in range(g["start"], g["start"] + g["size"])
            }
            loc = np.array([j for j, g in enumerate(layers) for _ in range(g["size"])])
            stage = np.array(
                [g["size"] if len(g["names"]) == 3 else 0 for g in layers]
            )[loc]
            sizes = np.array([g["size"] for g in layers])
            cuts = np.array([g["start"] for g in layers])
            start = [r for r in logs if r["event"] == "start"]
            commit = [r for r in logs if r["event"] == "commit"]
            n = np.array(
                [
                    sum(params[k][0].numel() for k in names)
                    for names, _ in group.values()
                ]
            )
            for t in range(0, 101, 10):
                state = torch.load(
                    d / f"checkpoints/epoch_{t + 5}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                m.load_state_dict(state["model"])
                used = set(state["selected"])
                assert used == {i for r in commit[:t] for i in r["selected"]}
                free = np.array([i not in used for i in range(2128)])
                width = np.add.reduceat(free.astype(int), cuts)

                def evaluate(pick, group=group):
                    saved = []
                    for i in pick:
                        names, c = group[i]
                        for k in names:
                            v = params[k][c]
                            saved.append((v, v.clone()))
                            v.zero_()
                    pred = torch.cat([m(b) for b in x.split(250)])
                    for v, b in saved:
                        v.copy_(b)
                    return torch.nn.functional.cross_entropy(pred, y).item(), (
                        pred.argmax(1) == y
                    ).sum().item() / 25

                base = evaluate([])
                ref = hist[t + 4]["validation"]
                assert (
                    abs(base[1] - ref["top1"]) <= 0.081
                    and abs(base[0] - ref["loss"]) < 0.0002
                ), (base, ref)
                plans = {"base": []}
                err1 = err2 = None
                if t < 100:
                    z = start[t]
                    with np.load(
                        d / f"diagnostics/scores/step_{z['step']:08d}.npz"
                    ) as raw:
                        assert set(raw["used"]) == used
                        scores = np.stack([raw[k] for k in z["keys"]])
                    vals = [
                        torch.cat(
                            [params[k].reshape(g["size"], -1) for k in g["names"]], 1
                        ).double()
                        for g in layers
                    ]
                    l1 = torch.cat([v.abs().sum(1) for v in vals]).cpu().numpy() / (
                        n + 1e-6
                    )
                    rms = np.sqrt(
                        torch.cat([v.square().sum(1) for v in vals]).cpu().numpy() / n
                    )
                    err1 = max(abs(norm(l1) - scores[0]))
                    err2 = max(abs(norm(rms) - scores[1]))
                    assert max(err1, err2) < 1e-5, (err1, err2)
                    alpha = np.array(hist[t + 5]["alpha"], np.float32)
                    alpha /= alpha.sum()
                    fused = sum(v * w for v, w in zip(scores, alpha))
                    actual = commit[t]["selected"]
                    quota = len(actual)

                    def pick(
                        v,
                        k=1,
                        width=width,
                        layers=layers,
                        free=free,
                        loc=loc,
                        quota=quota,
                    ):
                        cap = width - np.where(
                            np.array(
                                [
                                    len(g["names"]) == 3 and g["size"] == 16
                                    for g in layers
                                ]
                            ),
                            k,
                            1,
                        )
                        result = []
                        for i in np.argsort(v, kind="stable"):
                            if free[i] and cap[loc[i]] > 0:
                                result.append(int(i))
                                cap[loc[i]] -= 1
                                if len(result) == quota:
                                    return result
                        raise ValueError("quota")

                    assert set(actual) == set(pick(fused))
                    plans.update(
                        actual=actual,
                        equal=pick(sum(scores * 0.2)),
                        floor2=pick(fused, 2),
                        floor4=pick(fused, 4),
                        width=pick(
                            fused
                            * np.where(stage > 0, np.sqrt(sizes[loc] / width[loc]), 1)
                        ),
                    )
                    calibrated = fused.copy()
                    for st in [16, 32, 64]:
                        mask = free & (stage == st) & (width[loc] > 1)
                        if mask.any():
                            calibrated[mask] *= np.sqrt(
                                np.median(fused[free & (stage > 0) & (width[loc] > 1)])
                                / np.median(fused[mask])
                            )
                    plans["stage"] = pick(calibrated)
                    for st in [16, 32, 64]:
                        ok = np.flatnonzero(free & (stage == st) & (width[loc] > 1))
                        if len(ok):
                            plans[f"low{st}"] = [int(ok[np.argmin(fused[ok])])]
                cache = {(): base}
                for name, plan in plans.items():
                    key = tuple(sorted(plan))
                    if key not in cache:
                        cache[key] = evaluate(plan)
                    loss, acc = cache[key]
                    r = {
                        "seed": s,
                        "arm": a,
                        "t": t,
                        "rule": name,
                        "selected": " ".join(map(str, key)),
                        "s1": sum(stage[i] == 16 for i in key),
                        "s2": sum(stage[i] == 32 for i in key),
                        "s3": sum(stage[i] == 64 for i in key),
                        "loss": loss,
                        "acc": acc,
                        "delta": loss - base[0],
                        "drop": base[1] - acc,
                        "base_err": base[0] - ref["loss"],
                        "l1_err": err1,
                        "rms_err": err2,
                    }
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=r)
                        writer.writeheader()
                    writer.writerow(r)
                f.flush()
                print(s, a, t, len(cache), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
