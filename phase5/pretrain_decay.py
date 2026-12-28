"""Check the last two saved states against a zero-task-gradient SGD recurrence on copies."""

import csv
import math

import numpy as np
import torch
from pretrain_origin import base, load, model, paths, save


def channel_view(z, role):
    if role == "out":
        z = z.transpose(0, 1)
    return z.reshape(z.shape[0], -1)


def main():
    with open("best_channels.csv", encoding="utf8") as f:
        records = list(csv.DictReader(f))
    first, last = map(load, [paths["best"], paths["last"]])
    m = model(base, 110)
    names = [n for n, _ in m.named_parameters()]
    for ck in [first, last]:
        g = ck["optimizer"]["param_groups"]
        assert (
            len(g) == 1
            and g[0]["nesterov"]
            and g[0]["params"] == list(range(len(names)))
        )
        assert all(
            ck["optimizer"]["state"][i]["momentum_buffer"].shape
            == ck["state_dict"][n].shape
            for i, n in enumerate(names)
        )
    cfg = first["optimizer"]["param_groups"][0]
    lr = cfg["lr"]
    mu = cfg["momentum"]
    wd = cfg["weight_decay"]
    n = int(
        last["state_dict"]["bn1.num_batches_tracked"]
        - first["state_dict"]["bn1.num_batches_tracked"]
    )
    assert n == 391
    flags = {
        (int(r["block"]), int(r["channel"])): int(r["inactive"])
        for r in records
        if r["stage"] == "1" and r["split"] == "test"
    }
    fields = []
    blocks = []
    for bi, b in enumerate(m.layer1):
        prefix = f"layer1.{bi}."
        for role, key in [
            ("in", "conv1.weight"),
            ("gamma", "bn1.weight"),
            ("beta", "bn1.bias"),
            ("out", "conv2.weight"),
        ]:
            k = prefix + key
            idx = names.index(k)
            start = first["state_dict"][k]
            x = start.clone().cuda()
            v = first["optimizer"]["state"][idx]["momentum_buffer"].clone().cuda()
            for _ in range(n):
                grad = x.mul(wd)
                v.mul_(mu).add_(grad)
                x.add_(grad.add_(v, alpha=mu), alpha=-lr)
            for what, a, y in [
                ("weight", x, last["state_dict"][k]),
                ("momentum", v, last["optimizer"]["state"][idx]["momentum_buffer"]),
            ]:
                pred = channel_view(a.cpu(), role)
                obs = channel_view(y, role)
                for c, (z, o) in enumerate(zip(pred, obs)):
                    fields.append(
                        {
                            "block": bi + 1,
                            "channel": c,
                            "inactive": flags[bi + 1, c],
                            "role": role,
                            "what": what,
                            "equal": int(torch.equal(z, o)),
                            "maxerr": (z - o).abs().max().item(),
                            "rel": (z - o).norm().item() / max(1e-35, o.norm().item()),
                        }
                    )

        def state(k, prefix=prefix):
            return first["state_dict"][prefix + k].double()

        gamma = state("bn2.weight")
        beta = state("bn2.bias")
        mean = state("bn2.running_mean")
        var = state("bn2.running_var")
        constant = beta - mean * gamma / (var + b.bn2.eps).sqrt()
        blocks.append(
            {
                "block": bi + 1,
                "active": 16 - sum(flags[bi + 1, c] for c in range(16)),
                "bn2_abs_gamma": gamma.abs().median().item(),
                "bn2_abs_beta": beta.abs().median().item(),
                "bn2_var": var.median().item(),
                "bn2_zero_rms": constant.square().mean().sqrt().item(),
                "bn2_zero_max": constant.abs().max().item(),
            }
        )
    save("decay_check", fields)
    save("bn2", blocks)
    w = 1.0
    v = 0.0
    t = []
    for ep in range(200):
        eta = 0.05 * (1 + math.cos(math.pi * ep / 200))
        for _ in range(n):
            g = w * wd
            v = mu * v + g
            w -= eta * (g + mu * v)
        t.append({"epoch": ep + 1, "lr": eta, "zero_gradient_factor": w})
    save("decay_reference", t)
    for role in ["in", "gamma", "beta", "out"]:
        for off in [1, 0]:
            for what in ["weight", "momentum"]:
                u = [
                    r
                    for r in fields
                    if r["role"] == role and r["inactive"] == off and r["what"] == what
                ]
                print(
                    role,
                    off,
                    what,
                    sum(r["equal"] for r in u),
                    np.median([r["rel"] for r in u]),
                    max(r["rel"] for r in u),
                )


if __name__ == "__main__":
    main()
