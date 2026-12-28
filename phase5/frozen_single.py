"""One group at a time, balanced across blocks. Validation only."""

import sys

import numpy as np
import torch
from frozen_three import base, files, hashes, inputs, layers, masked_forward, model, sha
from pretrain_origin import save


@torch.no_grad()
def main(worker):
    rng = np.random.default_rng(496)
    jobs = []
    for g in layers:
        indices = np.arange(g["start"], g["start"] + g["size"])
        for k in (
            indices
            if len(g["names"]) > 3
            else rng.choice(indices, size=6, replace=False)
        ):
            jobs.append((int(k), g))
    _, _, x, y = next(inputs())
    x = x[-2500:]
    y = y[-2500:]
    results = []
    for j in range(3):
        assert sha(files[j]) == hashes[j]
        m = model(base, 110)
        m.load_state_dict(
            torch.load(files[j], map_location="cpu", weights_only=True)["state_dict"]
        )
        m.eval().cuda()
        mean, std = (
            ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
            if j == 2
            else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        )
        a, b = [
            torch.tensor(v, device="cuda")[None, :, None, None] for v in [mean, std]
        ]
        z = (x - a) / b
        check = masked_forward(m)
        before = check([], z, y)
        for i, g in jobs[worker::4]:
            d = check([i], z, y) - before
            results.append(
                {
                    "model": f"P{j}",
                    "id": i,
                    "stage": {16: 1, 32: 2, 64: 3}[g["size"]],
                    "layer": g["start"],
                    "shared": int(len(g["names"]) > 3),
                    "loss": float(d[0].mean()),
                    "drop": -float(d[1].mean()),
                }
            )
        assert (check([], z, y) == before).all()
        print(j, len(results), flush=True)
    save(f"single_{worker}", results)


if __name__ == "__main__":
    main(int(sys.argv[1]))
