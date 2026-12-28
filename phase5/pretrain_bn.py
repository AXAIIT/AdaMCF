"""First-stage diagnostics with temporary hooks. No mutation of model state."""

import csv

import numpy as np
import torch
from pretrain_origin import base, dataset, load, model, paths, save


@torch.inference_mode()
def main():
    with open("best_channels.csv", encoding="utf8") as f:
        records = list(csv.DictReader(f))
    m = model(base, 110)
    m.load_state_dict(load(paths["best"])["state_dict"])
    m.cuda().eval()
    x, y = dataset()
    mean, std = [
        torch.tensor(v, device="cuda")[None, :, None, None]
        for v in ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    ]
    off = (
        torch.tensor(
            [
                int(r["inactive"])
                for r in records
                if r["split"] == "test" and r["stage"] == "1"
            ],
            device="cuda",
        )
        .bool()
        .reshape(18, 16)
    )
    results = []
    for op in [
        "original",
        "batch_stats",
        "zero_beta",
        "unit_gamma",
        "unit_both",
        "remove_277",
        "remove_11",
        "remove_15_branches",
    ]:
        hooks = []
        peak = torch.zeros(18, 16, device="cuda")
        for j, b in enumerate(m.layer1):

            def fn(bn, inp, out, j=j, op=op, peak=peak):
                a = inp[0]
                mask = off[j][None, :, None, None]
                u = out
                if op == "batch_stats":
                    mu = a.mean((0, 2, 3))
                    var = a.var((0, 2, 3), unbiased=False)
                    z = (a - mu[None, :, None, None]) / (var + bn.eps).sqrt()[
                        None, :, None, None
                    ]
                    u = torch.where(
                        mask,
                        z * bn.weight[None, :, None, None]
                        + bn.bias[None, :, None, None],
                        out,
                    )
                if op in ["zero_beta", "unit_gamma", "unit_both"]:
                    z = (a - bn.running_mean[None, :, None, None]) / (
                        bn.running_var + bn.eps
                    ).sqrt()[None, :, None, None]
                    if op == "zero_beta":
                        z = z * bn.weight[None, :, None, None]
                    if op == "unit_gamma":
                        z = z + bn.bias[None, :, None, None]
                    u = torch.where(mask, z, out)
                if op in ["remove_277", "remove_11"]:
                    u = out.masked_fill(mask if op == "remove_277" else ~mask, 0)
                peak[j] = torch.maximum(peak[j], u.amax((0, 2, 3)))
                return u

            hooks.append(b.bn1.register_forward_hook(fn))
            if op == "remove_15_branches" and off[j].all():
                hooks.append(
                    b.bn2.register_forward_hook(
                        lambda mod, inp, out: torch.zeros_like(out)
                    )
                )
        pred = torch.cat(
            [
                m(
                    (
                        torch.as_tensor(z, device="cuda")
                        .permute(0, 3, 1, 2)
                        .contiguous()
                        .float()
                        / 255
                        - mean
                    )
                    / std
                )
                for z in np.split(x, 40)
            ]
        ).cpu()
        if op == "original":
            ref = pred.clone()
        results.append(
            {
                "op": op,
                "positive": int((peak[off] > 0).sum()),
                "above_1e6": int((peak[off] > 1e-6).sum()),
                "above_1e3": int((peak[off] > 1e-3).sum()),
                "top1": float(100 * np.mean(pred.argmax(1).numpy() == y)),
                "ce": torch.nn.functional.cross_entropy(
                    pred, torch.as_tensor(y)
                ).item(),
                "flips": int((pred.argmax(1) != ref.argmax(1)).sum()),
                "max_logit": float((pred - ref).abs().max()),
            }
        )
        for h in hooks:
            h.remove()
    save("bn_interventions", results)


if __name__ == "__main__":
    main()
