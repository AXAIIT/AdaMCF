"""Paired single swaps between stages 2/3, evaluated on frozen states."""

import csv
import itertools
import sys

import numpy as np
import torch
from capacity_probe import CIFAR100, dirs, lines, resnet110


@torch.inference_mode()
def main(shard):
    ds = CIFAR100("/workspace/data/cifar100", train=True, download=False)
    ids = np.load(dirs[0] / "101/C/ids.npz")["validation"]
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
    with open(f"swap_{shard}.csv", "x", newline="") as f:
        writer = None
        for s, a in list(itertools.product(range(101, 106), "CDEFGH"))[shard::4]:
            d = dirs[int(a not in "CD")] / str(s) / a
            hist = lines(d / "epochs.jsonl")
            logs = lines(d / "diagnostics/zo.jsonl")
            groups = logs[0]["layers"]
            gi = {
                i: (g["names"], i - g["start"])
                for g in groups
                for i in range(g["start"], g["start"] + g["size"])
            }
            loc = np.repeat(np.arange(57), [g["size"] for g in groups])
            st = np.array([g["size"] if len(g["names"]) == 3 else 0 for g in groups])[
                loc
            ]
            cuts = np.array([g["start"] for g in groups])
            starts = [r for r in logs if r["event"] == "start"]
            commits = [r for r in logs if r["event"] == "commit"]
            for t in range(40, 100, 10):
                state = torch.load(
                    d / f"checkpoints/epoch_{t + 5}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                m.load_state_dict(state["model"])
                free = np.ones(2128, bool)
                free[state["selected"]] = False
                width = np.add.reduceat(free.astype(int), cuts)
                z = starts[t]
                with np.load(d / f"diagnostics/scores/step_{z['step']:08d}.npz") as raw:
                    X = np.stack([raw[k] for k in z["keys"]])
                alpha = np.array(hist[t + 5]["alpha"], np.float32)
                alpha /= alpha.sum()
                v = sum(w * u for w, u in zip(alpha, X))
                actual = set(commits[t]["selected"])
                remaining = free.copy()
                remaining[list(actual)] = False
                w2 = np.add.reduceat(remaining.astype(int), cuts)

                def evaluate(plan, gi=gi):
                    saved = []
                    for i in plan:
                        names, c = gi[i]
                        for k in names:
                            q = params[k][c]
                            saved.append((q, q.clone()))
                            q.zero_()
                    pred = torch.cat([m(b) for b in x.split(250)])
                    for q, b in saved:
                        q.copy_(b)
                    return torch.nn.functional.cross_entropy(pred, y).item(), (
                        pred.argmax(1) == y
                    ).sum().item() / 25

                base = evaluate(actual)
                for src, dst in [(32, 64), (64, 32)]:
                    inside = [i for i in actual if st[i] == src]
                    if not inside:
                        continue
                    outside = np.flatnonzero(remaining & (w2[loc] > 1) & (st == dst))
                    keep = max(inside, key=lambda i: (v[i], i))
                    cut = int(outside[np.argmin(v[outside])])
                    assert v[cut] >= v[keep]
                    alt = evaluate(actual - {keep} | {cut})
                    r = dict(
                        seed=s,
                        arm=a,
                        t=t,
                        keep=keep,
                        cut=cut,
                        protect=src,
                        keep_width=width[loc[keep]],
                        cut_width=width[loc[cut]],
                        gap=v[cut] - v[keep],
                        base_loss=base[0],
                        base_acc=base[1],
                        alt_loss=alt[0],
                        alt_acc=alt[1],
                        extra_loss=alt[0] - base[0],
                        extra_drop=base[1] - alt[1],
                        **{
                            k: float(u[cut] - u[keep])
                            for k, u in zip(["L1", "RMS", "Cos", "Fisher", "GW"], X)
                        },
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=r)
                        writer.writeheader()
                    writer.writerow(r)
                f.flush()
            print(s, a, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
