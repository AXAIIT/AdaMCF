"""Paired refit of the saved pruned subnet with Adaptive_Fusion.py hyperparameters."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase11"))
import train
from pretrain_origin import dataset

base = Path("/workspace/OTOv2_v2/experiments")


def main(arm):
    root = base / (
        "adamcf_phase11/a7a9986897ac382fbc594a23d9191081f136b12f/run/full/110/G21"
        if arm == "C"
        else "adamcf_scale/ff0e2b888411128e56ac8cf8a51efc1f1bd83361/run/full/110_" + arm
    )
    path = root / "checkpoints/pruned_initial.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    pr = json.loads((root / "pruned.json").read_bytes())
    m, layers, _, _, x, y, _, norm = train.setup(110)
    net, widths = train.compact(m, layers, set(ck["selected"]))
    assert widths == pr["widths"] and sorted(ck["selected"]) == pr["selected"]
    net.load_state_dict(ck["model"])
    data, labels = dataset(ten=False)
    tx = norm(
        torch.tensor(data, device="cuda").permute(0, 3, 1, 2).contiguous().float() / 255
    )
    ty = torch.tensor(labels, device="cuda")
    pre = train.metrics(net, tx, ty, 64)
    assert pre["top1"] == pr["pruned"]["top1"] and train.sizes(net, tx) == pr["compact"]
    train.save(
        "meta.json",
        {
            "arm": arm,
            "source": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rev": os.environ["REV"],
            "pre": pre,
            "compact": pr["compact"],
            "seed": 42,
            "batch": 128,
            "lr": 0.01,
            "epochs": 200,
            "weight_decay": 0.0001,
            "momentum": 0.9,
            "nesterov": True,
        },
    )
    opt = torch.optim.SGD(
        net.parameters(),
        lr=0.01,
        momentum=0.9,
        nesterov=True,
        weight_decay=1e-4,
        foreach=True,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
    full = torch.arange(50000, device="cuda")
    best = -1
    for e in range(1, 201):
        start = train.tick()
        net.train()
        xx, yy = train.augment(x, y, full, 104 + e, norm)
        lr = opt.param_groups[0]["lr"]
        loss_sum = torch.zeros((), device="cuda")
        for xb, yb in zip(xx.split(128), yy.split(128)):
            opt.zero_grad(set_to_none=True)
            loss = train.cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(xb)
        schedule.step()
        metrics = train.metrics(net, tx, ty, 128)
        train.log(
            "epochs",
            epoch=e,
            n=len(yy),
            steps=len(xx.split(128)),
            lr=lr,
            loss=float(loss_sum / len(yy)),
            test=metrics,
            seconds=train.tick() - start,
        )
        if metrics["top1"] > best:
            best = metrics["top1"]
            epoch = e
            train.checkpoint(
                "best.pt", model=net.state_dict(), epoch=e, selected=ck["selected"]
            )
    train.checkpoint(
        "last.pt", model=net.state_dict(), epoch=e, selected=ck["selected"]
    )
    net.load_state_dict(
        torch.load("best.pt", weights_only=True, map_location="cpu")["model"]
    )
    assert train.metrics(net, tx, ty, 128)["top1"] == best
    train.save("final.json", {"best": best, "epoch": epoch, "last": metrics["top1"]})


if __name__ == "__main__":
    main(sys.argv[1])

