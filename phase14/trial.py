"""Phase 11 natural pruning, Phase 12 full refit. Only the quota changes."""

import math
import sys
from pathlib import Path

from settings import DEFAULT, PARAMS, RATES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase12"))
import paper


class Trial(paper.Paper):
    natural = True

    def __init__(self, arm, n):
        super().__init__(arm)
        self.n = n

    def config(self, smoke):
        rate = (
            RATES[self.job]
            if self.n == DEFAULT.get(self.job)
            else math.ceil(self.n * 10000 / 1072) / 10000
        )
        assert int(rate * 1072) == self.n
        return {
            "job": self.job,
            "group_rate": rate,
            "alignment": "shared"
            if self.job == "G21"
            else ("params" if PARAMS else "flops"),
            "warm": 1 if smoke else 5,
            "periods": 2 if smoke else 100,
            "total": 12 if smoke else self.n,
            "prune": {
                "lr": 0.01,
                "weight_decay": 0.0001,
                "budget": "uniform",
                "training": 40000,
                "schedule": "epoch cosine",
                "resource_correction": False,
            },
            "finetune": {
                "epochs": 1 if smoke else 300,
                "lr": 0.03,
                "weight_decay": 0.0005,
                "schedule": "per-step cosine",
                "training": 50000,
            },
            "batch": 128,
            "momentum": 0.9,
        }


if __name__ == "__main__":
    assert __debug__
    Path("checkpoints").mkdir()
    Path("scores").mkdir()
    job = sys.argv[1]
    if "--seed" in sys.argv:
        paper.train.SEED = int(sys.argv[sys.argv.index("--seed") + 1])
    paper.train.main(56, job, "--smoke" in sys.argv, Trial(job, int(sys.argv[2])))
