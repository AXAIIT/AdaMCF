"""Recover q=10 from saved scores only. No gradients or model fitting."""

import json
import sys

import numpy as np
import torch
from frozen_policies import load, models, pools
from frozen_three import (
    base,
    files,
    generate,
    groups,
    hashes,
    inputs,
    masked_forward,
    model,
    select,
    sha,
)


@torch.no_grad()
def main(worker):
    batches = list(inputs())
    for j, label in enumerate(models):
        t = load(label)[11]
        assert sha(files[j]) == hashes[j]
        m = model(base, 110)
        state = torch.load(files[j], map_location="cpu", weights_only=True)[
            "state_dict"
        ]
        m.load_state_dict(state)
        m.cuda().eval()
        mean, std = (
            ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
            if j == 2
            else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        )
        a, b = [
            torch.tensor(v, device="cuda")[None, :, None, None] for v in [mean, std]
        ]
        evaluate = masked_forward(m)
        for i, (s, ids, x, y) in enumerate(batches):
            if (j * 5 + i) % 4 != worker:
                continue
            tag = f"{label}_{s}"
            z = np.load(tag + ".npz")
            assert np.array_equal(ids, z["ids"])
            x = (x[128:] - a) / b
            y = y[128:]
            cache = {}
            broad = pools(t[s])["expanded"]
            with open("ten_" + tag + ".jsonl", "x") as f:
                for k, X, w in generate(z["raw"], z["n"]):
                    v = np.sum(X * w[:, None], axis=0).astype(np.float32)
                    plan = select(v, groups, [], 11, 1).selected
                    assert sorted(plan) == t[s][k]["plan"]
                    pick = tuple(sorted(select(v, groups, [], 10, 1).selected))
                    assert len(pick) == 10 and set(pick) < set(plan)
                    if k not in broad:
                        continue
                    if pick not in cache:
                        cache[pick] = evaluate(pick, x, y)
                    r = cache[pick]
                    assert np.isfinite(r).all()
                    f.write(
                        json.dumps(
                            {
                                "budget": 10,
                                "rule": k,
                                "alpha": w.tolist(),
                                "plan": pick,
                                "search": r[0, :4].tolist(),
                                "diag": r[0, 4:8].tolist(),
                                "val": r[0, 8:].tolist(),
                                "acc": r[1, 8:].tolist(),
                            }
                        )
                        + "\n"
                    )
            evaluate([], x, y)
            assert all(
                torch.equal(p.cpu(), state[k]) for k, p in m.state_dict().items()
            )
            print(label, s, len(cache), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
