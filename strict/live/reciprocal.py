"""Read-only reciprocal frozen probes and paired test predictions, no optimization."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from budget56 import ROOT, project
from guard import authorize

sys.path.insert(0, str(ROOT / "phase11"))
from network import compact, mask, setup
from pretrain_origin import dataset
from train import bank, choose

authorize()
src = Path(
    "/workspace/OTOv2_v2/experiments/strict56_training/d5297f01282bfc3377283ffe17218b107d5109bb/run/full"
)


@torch.no_grad()
def main(arm):
    m, layers, _, sha, x, y, ids, norm = setup(56)
    m.eval().requires_grad_(False)
    d = src / arm
    assert sha == json.loads((d / "meta.json").read_bytes())["checkpoint"]
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    probes = []
    for i in range(0, 100, 10):
        ck = torch.load(
            d / f"checkpoints/epoch_{5 + i}.pt", map_location="cpu", weights_only=True
        )
        used = set(ck["selected"])
        with np.load(d / f"scores/{i:03d}.npz") as f:
            z = f["z"]
            assert used == set(f["used"])
        # Use frozen BN buffers at entry, preceding the training minibatch.
        idx = list(ids["search"][i % 10]) + list(ids["diagnostic"].flatten())
        inputs = norm(x[idx]).split(125)
        labels = y[idx]
        ev = {}
        cache = {}

        def evaluate(plan, ev=ev, ck=ck, inputs=inputs, labels=labels):
            if plan not in ev:
                m.load_state_dict(ck["model"])
                mask(m, layers, plan)
                pred = torch.cat([m(b) for b in inputs])
                losses = torch.nn.functional.cross_entropy(
                    pred, labels, reduction="none"
                )
                ev[plan] = {
                    "ids": plan,
                    "search": float(losses[:500].mean()),
                    "diag": float(losses[500:].mean()),
                    "correct": int((pred[500:].argmax(1) == labels[500:]).sum()),
                }
            return ev[plan]

        def make(w, used=used, z=z, i=i, cache=cache):
            raw = choose(z, w, layers, used, ps[i]["quota"])
            return project(used, raw, np.array(w, np.float32) @ z, cache)

        candidates = [evaluate(make(w)) for w in bank(56, "G21")]
        picked = min(candidates, key=lambda p: p["search"])
        fixed = evaluate(make(bank(56, "A")[0]))
        assert list(fixed["ids"]) == ps[i]["sets"][ps[i]["references"]["A"]]["ids"]
        probes.append(
            {
                "arm": arm,
                "t": i + 1,
                "base": evaluate(()),
                "A": fixed,
                "G21": picked,
                "actual": evaluate(tuple(ps[i]["chosen"])),
                "candidates": candidates,
            }
        )
        assert all(torch.equal(v.cpu(), ck["model"][k]) for k, v in m.named_buffers())
        print(arm, i + 1, flush=True)
    (Path(arm + ".json")).write_text(json.dumps(probes, allow_nan=False))
    data, labels = dataset(ten=True)
    tx = norm(
        torch.tensor(data, device="cuda").permute(0, 3, 1, 2).contiguous().float() / 255
    )
    ty = torch.tensor(labels, device="cuda")
    arrays = {"labels": ty.cpu().numpy()}
    for key in ["pruned_initial", "best", "last"]:
        ck = torch.load(
            d / f"checkpoints/{key}.pt", map_location="cpu", weights_only=True
        )
        net, _ = compact(m, layers, set(ck["selected"]))
        net.load_state_dict(ck["model"])
        net.eval()
        pred = torch.cat([net(b) for b in tx.split(128)])
        top = pred.argmax(1)
        actual = int((top == ty).sum()) / 100
        expected = (
            json.loads((d / "pruned.json").read_bytes())["pruned"]["top1"]
            if key == "pruned_initial"
            else json.loads((d / "final.json").read_bytes())[key]
        )
        assert actual == expected
        arrays[key] = top.cpu().numpy()
        arrays[key + "_ce"] = (
            torch.nn.functional.cross_entropy(pred, ty, reduction="none").cpu().numpy()
        )
    np.savez_compressed(arm + ".npz", **arrays)
    Path(arm + ".ok").write_text("PASSED")


main(sys.argv[2])
