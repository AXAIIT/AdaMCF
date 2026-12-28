"""Channel activity on original and checkpoint-aligned states; no gradients."""

import csv
import itertools
import sys

import numpy as np
import torch
from capacity_probe import CIFAR100, dirs, lines, resnet110, root


@torch.inference_mode()
def main(shard):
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
    m = resnet110(num_classes=100).cuda().eval()
    with open(f"channels_{shard}.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "arm", "t", "id", "activation", "nonzero"])
        for s, a in list(itertools.product(range(101, 106), "CDEFGH"))[shard::4]:
            d = dirs[int(a not in "CD")] / str(s) / a
            groups = lines(d / "diagnostics/zo.jsonl")[0]["layers"]
            for t in ([-1] if (s, a) == (101, "C") else []) + list(range(0, 100, 10)):
                p = (
                    root / "test/Ablation/resnet110_cifar100/model/best_model.pth"
                    if t < 0
                    else d / f"checkpoints/epoch_{t + 5}.pt"
                )
                data = torch.load(p, map_location="cpu", weights_only=True)
                sd = data.get("state_dict", data.get("model", data))
                m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
                sums = torch.zeros(2128, device="cuda")
                peak = torch.zeros_like(sums)

                def record(k, z, sums=sums, peak=peak):
                    seg = slice(k, k + z.shape[1])
                    sums[seg].add_(z.square().mean((0, 2, 3)) / 10)
                    peak[seg] = torch.maximum(peak[seg], z.amax((0, 2, 3)))

                hooks = []
                for g in groups:
                    if len(g["names"]) > 3:
                        continue
                    key = next(n for n in g["names"] if n.endswith("conv1.weight"))
                    b = m.get_submodule(key.rsplit(".", 2)[0])
                    hooks.append(
                        b.conv2.register_forward_pre_hook(
                            lambda mod, z, k=g["start"]: record(k, z[0])
                        )
                    )
                for v in x.split(250):
                    m(v)
                for h in hooks:
                    h.remove()
                vals = sums.sqrt().cpu().numpy()
                hit = peak.cpu().numpy() > 0
                for g in groups:
                    if len(g["names"]) == 3:
                        for i in range(g["start"], g["start"] + g["size"]):
                            w.writerow([s, a, t, i, vals[i], int(hit[i])])
                f.flush()
            print(s, a, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
