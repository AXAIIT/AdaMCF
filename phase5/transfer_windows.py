"""Apply existing winners to the next small step after a common frozen equal-weight prefix."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from frozen_policies import load, pools, score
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


def run(worker):
    data = list(inputs())
    label = "P2"
    t = load(label)
    j = 2
    assert sha(files[j]) == hashes[j]
    state = torch.load(files[j], map_location="cpu", weights_only=True)["state_dict"]
    m = model(base, 110)
    m.load_state_dict(state)
    m.cuda().eval()
    mean, std = [
        torch.tensor(v, device="cuda")[None, :, None, None]
        for v in [[0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201]]
    ]
    jobs = [(i, q) for i in range(5) for q in (11, 53, 106, 213)]
    evaluate = masked_forward(m)
    rows = []
    for i, prefix in jobs[worker::4]:
        s, ids, x, y = data[i]
        x = (x[128:] - mean) / std
        y = y[128:]
        tag = label + "_" + str(s)
        z = np.load(tag + ".npz")
        assert np.array_equal(z["ids"], ids)
        rules = pools(t[11][s])["expanded"]
        scores = {
            k: np.sum(X * w[:, None], axis=0).astype(np.float32)
            for k, X, w in generate(z["raw"], z["n"])
            if k in rules
        }
        before = t[prefix][s]["equal"]["plan"]
        cache = {}
        for src in [0, 53, 106, 213, 426]:
            rule = (
                "equal"
                if not src
                else min(rules, key=lambda k, src=src, s=s: score(t[src][s][k]))
            )
            for q in (10, 11):
                add = select(scores[rule], groups, before, q, 1).selected
                plan = tuple(sorted(before + add))
                assert len(set(plan)) == prefix + q
                if plan not in cache:
                    cache[plan] = evaluate(plan, x, y)
                out = cache[plan]
                assert np.isfinite(out).all()
                rows.append(
                    {
                        "label": label,
                        "policy": rule,
                        "seed": s,
                        "prefix": prefix,
                        "source": src,
                        "q": q,
                        "plan": plan,
                        "diag": float(out[0, 4:8].mean()),
                        "val": float(out[0, 8:].mean()),
                        "acc": float(out[1, 8:].mean()),
                    }
                )
        print(s, prefix, len(cache), flush=True)
    evaluate([], x, y)
    assert all(torch.equal(v.cpu(), state[k]) for k, v in m.state_dict().items())
    Path(f"windows{worker}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    with torch.no_grad():
        run(int(sys.argv[1]))
