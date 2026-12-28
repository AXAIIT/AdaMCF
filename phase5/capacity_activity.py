"""Frozen feature and residual branch checks. Run beside capacity_probe.py."""

import csv
import hashlib
import itertools
import json
import sys

import numpy as np
import torch
from capacity_probe import CIFAR100, dirs, lines, resnet110, root
from torch import nn


def build(sd):
    m = resnet110(num_classes=100)
    for name, module in list(m.named_modules()):
        if not isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            continue
        shape = sd[name + ".weight"].shape
        if isinstance(module, nn.Conv2d):
            v = nn.Conv2d(
                shape[1], shape[0], shape[2], module.stride, module.padding, bias=False
            )
        elif isinstance(module, nn.Linear):
            v = nn.Linear(shape[1], shape[0])
        else:
            v = nn.BatchNorm2d(shape[0])
        parent, _, child = name.rpartition(".")
        setattr(m.get_submodule(parent), child, v)
    m.load_state_dict(sd)
    return m.eval().cuda()


@torch.inference_mode()
def main(shard):
    path = root / "test/Ablation/resnet110_cifar100/model"
    ids = np.load(dirs[0] / "101/C/ids.npz")["validation"]
    ds = CIFAR100("/workspace/data/cifar100", train=True, download=False)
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
    targets = [j for j in range(18) if j not in (0, 4)]
    digest = [
        hashlib.sha256((path / k).read_bytes()).hexdigest()
        for k in ["best_model.pth", "model.py"]
    ]
    with open(f"activity_{shard}.csv", "x", newline="") as f:
        w = None
        for s, a in list(itertools.product(range(101, 106), "CDEFGH"))[shard::4]:
            d = dirs[int(a not in "CD")] / str(s) / a
            meta = json.loads((d / "meta.json").read_text())
            assert [meta["checkpoint"], meta["model_source"]] == digest
            assert np.array_equal(ids, np.load(d / "ids.npz")["validation"])
            hist = lines(d / "epochs.jsonl")
            for t in (
                ([-1] if (s, a) == (101, "C") else [])
                + ([0, 20, 30, 40, 100] if a == "C" else [])
                + [101]
            ):
                file = (
                    path / "best_model.pth"
                    if t == -1
                    else d
                    / "checkpoints"
                    / ("finetuned.pt" if t == 101 else f"epoch_{t + 5}.pt")
                )
                sd = torch.load(file, map_location="cpu", weights_only=True)
                sd = sd.get("state_dict", sd.get("model", sd))
                m = build({k.removeprefix("module."): v for k, v in sd.items()})
                blocks = [*m.layer1, *m.layer2, *m.layer3]
                sums = [
                    torch.zeros(b.conv1.out_channels, device="cuda") for b in blocks
                ]

                def record(j, z, sums=sums):
                    sums[j].add_(z.square().mean((0, 2, 3)) / 10)

                def predict(m=m):
                    return torch.cat([m(v) for v in x.split(250)])

                hooks = [
                    b.conv2.register_forward_pre_hook(
                        lambda mod, z, j=j: record(j, z[0])
                    )
                    for j, b in enumerate(blocks)
                ]
                base = predict()
                for h in hooks:
                    h.remove()

                def ce(v):
                    return torch.nn.functional.cross_entropy(v, y).item()

                def acc(v):
                    return (v.argmax(1) == y).sum().item() / 25

                if t >= 0:
                    ref = hist[-1 if t == 101 else t + 4]["validation"]
                    assert (
                        abs(acc(base) - ref["top1"]) < 0.09
                        and abs(ce(base) - ref["loss"]) < 0.0002
                    ), (s, a, t, acc(base), ref)
                checks = [("S1x16", targets), ("B01", [0]), ("B05", [4])]
                if t == -1:
                    checks += [(f"B{j + 1:02d}", [j]) for j in targets]
                results = {}
                for label, ix in checks:
                    for rule in ["feature", "branch"]:
                        hooks = []
                        for j in ix:
                            b = blocks[j]
                            if rule == "feature":
                                hooks.append(
                                    b.conv2.register_forward_pre_hook(
                                        lambda mod, z: (torch.zeros_like(z[0]),)
                                    )
                                )
                            else:
                                hooks.append(
                                    b.bn2.register_forward_hook(
                                        lambda mod, z, v: torch.zeros_like(v)
                                    )
                                )
                        pred = predict()
                        for hook in hooks:
                            hook.remove()
                        results[label, rule] = (
                            ce(pred) - ce(base),
                            acc(base) - acc(pred),
                            int((pred.argmax(1) != base.argmax(1)).sum()),
                            (pred - base).abs().mean().item(),
                        )
                for j in range(55):
                    name = "S1x16" if j == 54 else f"B{j % 18 + 1:02d}"
                    ix = targets if j == 54 else [j]
                    act = torch.cat([sums[k].sqrt() for k in ix]).cpu().numpy()
                    rms = (
                        torch.cat(
                            [
                                blocks[k].conv1.weight.square().mean((1, 2, 3)).sqrt()
                                for k in ix
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                    r = {
                        "seed": s,
                        "arm": a,
                        "t": t,
                        "stage": j // 18 + 1 if j < 54 else 1,
                        "block": name,
                        "channels": len(act),
                        "silent": sum(act == 0),
                        "tiny": sum(act < 1e-6),
                        "act_max": max(act),
                        "act_median": np.median(act),
                        "conv_tiny": sum(rms < 1e-6),
                        "conv_max": max(rms),
                        "acc": acc(base),
                        "loss": ce(base),
                    }
                    for rule in ["feature", "branch"]:
                        for key, v in zip(
                            ["ce", "drop", "flips", "logit"],
                            results.get((name, rule), [None] * 4)
                            if r["stage"] == 1
                            else [None] * 4,
                        ):
                            r[rule + "_" + key] = v
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=r)
                        w.writeheader()
                    w.writerow(r)
                f.flush()
                print(s, a, t, results["S1x16", "feature"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
