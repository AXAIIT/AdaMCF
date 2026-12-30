"""Keep Phase 11 pruning and Phase 12 fine-tuning identical across criterion counts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase12"))
import five
import paper


class Trial(paper.Paper):
    banks = five.banks
    refs = five.refs
    five = True

    def config(self, smoke):
        return {
            "job": self.job,
            "warm": 1 if smoke else 5,
            "periods": 2 if smoke else 100,
            "total": 12 if smoke else 536,
            "criteria": [
                "L1",
                "weight RMS",
                "activation RMS",
                "squared momentum-adjusted gradient",
                "GW",
            ],
            "refs": self.refs,
            "prune": {
                "lr": 0.01,
                "weight_decay": 0.0001,
                "budget": "uniform",
                "training": 40000,
                "schedule": "epoch cosine",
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
    paper.train.main(56, job, len(sys.argv) > 2, Trial(job))
