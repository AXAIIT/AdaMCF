"""Benchmark cached-plan search on one GPU per fold, synchronized time. No model training."""

import csv
import json
import sys
import time

import numpy as np
import torch
from frozen_policies import load, pools, score
from frozen_three import base, files, inputs, masked_forward, model


@torch.no_grad()
def main(worker):
    t = load("P2")
    m = model(base, 110)
    state = torch.load(files[2], map_location="cpu", weights_only=True)["state_dict"]
    m.load_state_dict(state)
    m.cuda().eval()
    mean, std = [
        torch.tensor(v, device="cuda")[None, :, None, None]
        for v in [[0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201]]
    ]
    evaluate = masked_forward(m)
    with open("folds.csv", encoding="utf-8-sig") as f:
        folds = {
            (int(r["seed"]), int(r["size"])): r["pool"].split()
            for r in csv.DictReader(f)
            if r["model"] == "P2"
        }
    with open(f"timing_{worker}.jsonl", "x") as f:
        for i, (s, ids, x, y) in enumerate(inputs()):
            if i % 4 != worker:
                continue
            x = (x[128:628] - mean) / std
            y = y[128:628]
            for _ in range(4):
                evaluate([], x, y)
            for q in [213, 426]:
                v = t[q][s]
                allnames = pools(v)["expanded"]
                for rep in range(3):
                    for n in np.random.default_rng(972 + rep + i).permutation(
                        [8, 12, 16, 58]
                    ):
                        names = (
                            allnames
                            if n == 58
                            else [k for k in allnames if k in folds[s, n]]
                        )
                        assert len(names) == n
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        plans = list(dict.fromkeys(tuple(v[k]["plan"]) for k in names))
                        ce = [float(evaluate(plan, x, y)[0].mean()) for plan in plans]
                        best = plans[np.argmin(ce)]
                        torch.cuda.synchronize()
                        secs = time.perf_counter() - start
                        ref = min(names, key=lambda k, v=v: score(v[k]))
                        assert tuple(v[ref]["plan"]) == best
                        f.write(
                            json.dumps(
                                {
                                    "gpu": worker,
                                    "seed": s,
                                    "q": q,
                                    "size": int(n),
                                    "rep": rep,
                                    "unique": len(plans),
                                    "seconds": secs,
                                }
                            )
                            + "\n"
                        )
                        f.flush()
            evaluate([], x, y)
            assert all(
                torch.equal(z.cpu(), state[k]) for k, z in m.state_dict().items()
            )


if __name__ == "__main__":
    main(int(sys.argv[1]))
