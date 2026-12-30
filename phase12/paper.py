"""ResNet-56 paper settings with the Phase 11 spatial selector and uniform quotas."""

import copy
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase11"))
import train

archive = Path(
    "/workspace/OTOv2_v2/experiments/adamcf_phase11/a7a9986897ac382fbc594a23d9191081f136b12f/run/full/56"
)
jobs = {
    **{"FT" + a: (a, 536) for a in "ABCS"},
    "M": ("G21", 643),
    "H": ("G21", 750),
    "FT21": ("G21", 536),
    "FT66": ("G66", 536),
}


class Paper:
    def __init__(self, job):
        self.job = job
        self.reuse = job.startswith("FT")

    def config(self, smoke):
        warm, periods = (0, 0) if self.reuse else ((1, 2) if smoke else (10, 150))
        return {
            "job": self.job,
            "warm": warm,
            "periods": periods,
            "total": 12 if smoke and not self.reuse else jobs[self.job][1],
            "prune": {
                "lr": 0.003,
                "weight_decay": 0.0005,
                "budget": "uniform",
                "data": "full 50k; diagnostic and validation overlap SGD; diagnostic disjoint from search",
            },
            "finetune": {
                "epochs": 1 if smoke else 300,
                "lr": 0.03,
                "weight_decay": 0.0005,
            },
            "batch": 128,
            "momentum": 0.9,
            "schedule": "per-step cosine after linear warmup",
            "source": str(archive) if self.reuse else None,
        }

    @staticmethod
    def schedule(opt, steps, warm, periods):
        def factor(t):
            if t < warm * steps:
                return t / (warm * steps)
            return (1 + math.cos(math.pi * (t - warm * steps) / (periods * steps))) / 2

        return torch.optim.lr_scheduler.LambdaLR(opt, factor)

    @staticmethod
    def profile(m):
        sys.path.append("/opt/conda/envs/UniPruning310/lib/python3.11/site-packages")
        from thop import profile

        macs, params = profile(
            copy.deepcopy(m).cpu().eval(),
            inputs=(torch.zeros(1, 3, 32, 32),),
            verbose=False,
        )
        return {"flops": int(2 * macs), "params": int(params)}

    def initial(self, m, dense, smoke):
        self.dense = self.profile(m)
        if not smoke:
            assert dense["top1"] == 93.27
        train.save("dense_thop.json", self.dense)

    def restore(self, m, arm):
        d = archive / arm
        ck = torch.load(
            d / "checkpoints/epoch_105.pt", weights_only=True, map_location="cpu"
        )
        m.load_state_dict(ck["model"])
        return set(ck["selected"])

    def sizes(self, net, pruned, arm, smoke):
        if self.reuse:
            d = archive / arm
            ck = torch.load(
                d / "checkpoints/pruned_initial.pt",
                weights_only=True,
                map_location="cpu",
            )
            assert all(
                torch.equal(t.cpu(), ck["model"][k])
                for k, t in net.state_dict().items()
            )
            if not smoke:
                assert (
                    pruned["top1"]
                    == json.loads((d / "pruned.json").read_bytes())["pruned"]["top1"]
                )
        stats = self.profile(net)
        train.save(
            "thop.json",
            dict(
                dense=self.dense,
                compact=stats,
                **{k + "_cut": 100 * (1 - stats[k] / v) for k, v in self.dense.items()},
            ),
        )


if __name__ == "__main__":
    assert __debug__
    Path("checkpoints").mkdir()
    Path("scores").mkdir()
    job = sys.argv[1]
    train.main(56, jobs[job][0], len(sys.argv) > 2, Paper(job))
