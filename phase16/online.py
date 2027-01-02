"""Online scale panel, deterministic rotation of existing 500-image blocks."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase14"))
from trial import Trial, paper

train = paper.train
stages = {"A": [], "B": [2], "C": [1], "D": [10], "E": [1, 2, 5, 10], "F": [2, 5, 10]}


class Natural(Trial):
    def config(self, smoke):
        cfg = super().config(smoke)
        cfg["alignment"] = "none"
        return cfg


class Policy:
    def __init__(self, arm):
        self.arm = arm
        self.rounds = stages[arm]

    def description(self):
        return {
            "arm": self.arm,
            "blocks": self.rounds,
            "block_size": 500,
            "microbatch": 125,
            "keep": "ceil-half, minimum two",
            "group_rate": 0.5,
            "resource_correction": False,
        }

    def weights(self, depth):
        if self.arm == "A":
            return [[0, 0.5, 0.5]]
        if self.arm == "B":
            return [[0, i / 10, (10 - i) / 10] for i in range(3, 8)]
        return train.bank(depth, "G21")

    @torch.no_grad()
    def search(self, m, virtual, layers, plans, unique, p, ids, x, y, norm):
        order = [(p + j) % 10 for j in range(10)]
        live = list(range(len(unique)))
        trace = []
        cost = {k: [] for k in unique}
        prev = 0
        if len(live) > 1:
            for end in self.rounds:
                start = train.tick()
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                indices = ids["search"][order[prev:end]].reshape(-1)
                xx, yy = norm(x[indices]), y[indices]
                for j in live:
                    virtual.load_state_dict(m.state_dict())
                    train.mask(virtual, layers, unique[j])
                    pred = torch.cat([virtual(batch) for batch in xx.split(125)])
                    ce = (
                        train.cross_entropy(pred, yy, reduction="none")
                        .reshape(-1, 125)
                        .mean(1)
                    )
                    cost[unique[j]].extend(ce.tolist())
                b.record()
                b.synchronize()
                ranked = sorted(live, key=lambda j: sum(cost[unique[j]]))
                keep = 1 if end == self.rounds[-1] else max(2, (len(live) + 1) // 2)
                survivors = sorted(ranked[:keep])
                trace.append(
                    {
                        "start": prev,
                        "end": end,
                        "live": live,
                        "kept": survivors,
                        "winner": ranked[0],
                        "gpu_ms": a.elapsed_time(b),
                        "wall_s": train.tick() - start,
                    }
                )
                prev = end
                live = survivors
        else:
            cost = {}
        assert len(live) == 1 and all(np.isfinite(v).all() for v in cost.values())
        fw = sum(len(v) for v in cost.values())
        return (
            cost,
            plans.index(unique[live[0]]),
            {"search_fw": fw, "rounds": trace, "order": order},
        )


if __name__ == "__main__":
    assert __debug__
    depth = int(sys.argv[1])
    arm = sys.argv[2]
    smoke = "--smoke" in sys.argv
    Path("checkpoints").mkdir()
    Path("scores").mkdir()
    train.main(
        depth, arm, smoke, Natural(arm, 536) if depth == 56 else None, Policy(arm)
    )
