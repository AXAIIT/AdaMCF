"""Isolate ordinary-channel scaling by keeping the actual equal-plan shared IDs fixed."""

import json
import sys

import numpy as np
import torch
from frozen_policies import load
from frozen_three import (
    base,
    files,
    generate,
    groups,
    inputs,
    layers,
    masked_forward,
    model,
    normalized,
    select,
)


def main(worker):
    batches = list(inputs())
    shared = np.repeat(
        [len(g["names"]) > 3 for g in layers], [g["size"] for g in layers]
    )
    for j in range(3):
        label = f"P{j}"
        tables = load(label)
        m = model(base, 110)
        m.load_state_dict(
            torch.load(files[j], map_location="cpu", weights_only=True)["state_dict"]
        )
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
            z = np.load(f"{label}_{s}.npz")
            assert np.array_equal(ids, z["ids"])
            raw = z["raw"]
            n = z["n"]
            x = (x[128:] - a) / b
            y = y[128:]
            with open(f"size_{label}_{s}.jsonl", "x") as f:
                for q, t in tables.items():
                    eq = t[s]["equal"]
                    ref = set(eq["plan"])
                    mask = sorted(i for i in ref if shared[i])
                    cache = {}
                    for rule, X, w in generate(raw, n):
                        if rule != "equal" and not rule.startswith(
                            ("F0", "F1", "G0", "G1", "FG")
                        ):
                            continue
                        # Preserve the L2 scale of each criterion restricted to ordinary groups.
                        if rule != "equal":
                            beta = float(rule.lstrip("FG"))
                            idx = (
                                [3, 4]
                                if rule.startswith("FG")
                                else [3]
                                if rule.startswith("F")
                                else [4]
                            )
                            X = normalized(raw)
                            for k in idx:
                                v = X[k, ~shared] / n[~shared] ** beta
                                X[k, ~shared] = (
                                    v
                                    * np.linalg.norm(X[k, ~shared])
                                    / np.linalg.norm(v)
                                )
                        score = np.sum(X * w[:, None], axis=0).astype(np.float32)
                        score[shared] = 10000.0
                        plan = tuple(
                            sorted(
                                select(score, groups, [], q - len(mask), 1).selected
                                + mask
                            )
                        )
                        assert (
                            len(plan) == q
                            and sorted(k for k in plan if shared[k]) == mask
                        )
                        if plan not in cache:
                            cache[plan] = evaluate(plan, x, y)[0]
                        result = cache[plan]
                        if rule == "equal":
                            assert set(plan) == ref and np.allclose(
                                result, eq["search"] + eq["diag"] + eq["val"], atol=1e-5
                            )
                        f.write(
                            json.dumps(
                                {
                                    "model": label,
                                    "seed": s,
                                    "q": q,
                                    "rule": rule,
                                    "plan": plan,
                                    "swaps": q - len(set(plan) & ref),
                                    "diag": float(result[4:8].mean()),
                                    "val": float(result[8:].mean()),
                                }
                            )
                            + "\n"
                        )
            print(label, s, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main(int(sys.argv[1]))
