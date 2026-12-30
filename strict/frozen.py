"""Frozen-only forward evaluation on archived states; no optimizer or gradient path."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from guard import TARGET, authorize, resources, widths, within

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase11"))
from network import compact, mask, setup

authorize()
archive = Path("/workspace/OTOv2_v2/experiments")
three = archive / "adamcf_phase11/a7a9986897ac382fbc594a23d9191081f136b12f/run/full/56"
five = archive / "adamcf_phase13/1a9ea3499805df5ad42ed40d620c2e4010e9b66e/run/full"


@torch.no_grad()
def main():
    m, layers, _count, sha, x, y, ids, norm = setup(56)
    m.eval().requires_grad_(False)
    shard = int(sys.argv[2])
    for file in sorted(Path("plans").glob("*.json"))[shard::4]:
        start = time.monotonic()
        rec = json.loads(file.read_bytes())
        targets = rec.get("targets", {"G": TARGET["G"], "P": TARGET["P"]})
        TARGET.update({k: np.array(v) for k, v in targets.items()})
        arm = rec["arm"]
        assert rec["checkpoint"] == sha
        i = rec["prefix"]
        prefix = set(rec["used"])
        d = (five if arm.endswith("5") else three) / arm
        ck = torch.load(
            d / f"checkpoints/epoch_{rec['epoch']}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert set(ck["selected"]) <= prefix and len(ck["selected"]) == round(
            (rec["epoch"] - 5) * 5.36
        )
        if i % 10 == 0:
            assert set(ck["selected"]) == prefix
        search = ids["search"][i % 10]
        diag = ids["diagnostic"].flatten()
        assert not set(search).intersection(diag)
        ix = list(search) + list(diag)
        inputs = norm(x[ix]).split(125)
        labels = y[ix]
        unique = {(): 0}
        for p in rec["plans"]:
            for key in ["native", "raw", *targets]:
                if p.get(key) is None:
                    continue
                u = tuple(p[key])
                assert not prefix.intersection(u) and len(set(u)) == len(u)
                if p["mode"] not in ("step", "ten") and key in targets:
                    assert within(widths(prefix | set(u)), key)
                p[key] = unique.setdefault(u, len(unique))
        measurements = []
        for u in unique:
            m.load_state_dict(ck["model"])
            removed = prefix | set(u)
            mask(m, layers, removed)
            a = torch.cat([m(batch) for batch in inputs])
            ce = (
                torch.nn.functional.cross_entropy(a, labels, reduction="none")
                .view(-1, 125)
                .mean(1)
            )
            assert torch.isfinite(ce).all()
            match = a.argmax(1) == labels
            measurements.append(
                {
                    "ids": u,
                    "ce": ce.tolist(),
                    "search": float(ce[:4].mean()),
                    "held": float(ce[4:].mean()),
                    "correct": int(match[500:].sum()),
                    "cost": resources(widths(removed)).tolist(),
                }
            )
        checks = []
        for key in targets:
            for mode in sorted({p["mode"] for p in rec["plans"]}):
                group = [
                    p[key]
                    for p in rec["plans"]
                    if p["mode"] == mode and p.get(key) is not None
                ]
                if not group:
                    continue
                j = min(group, key=lambda j: measurements[j]["search"])
                m.load_state_dict(ck["model"])
                removed = prefix | set(measurements[j]["ids"])
                mask(m, layers, removed)
                net, w = compact(m, layers, removed)
                assert list(map(len, w)) == widths(removed).tolist()
                delta = (net.eval()(inputs[4]) - m(inputs[4])).abs().max().item()
                assert delta < 0.002
                checks.append({"key": key, "mode": mode, "idx": j, "err": delta})
        assert all(torch.equal(v.cpu(), ck["model"][k]) for k, v in m.named_buffers())
        rec.update(checks=checks, evals=measurements, seconds=time.monotonic() - start)
        tmp = Path("measured") / file.with_suffix(".tmp").name
        tmp.write_text(json.dumps(rec, allow_nan=False))
        tmp.replace(tmp.with_suffix(".json"))
        print(file, len(unique), rec["seconds"], flush=True)


main()
