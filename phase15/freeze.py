"""Frozen replay. No optimizer, backward, parameter updates or saved model changes."""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase11"))
import train
from network import mask, setup


def read(p):
    return json.loads(p.read_bytes())


@torch.no_grad()
def run(depth, seed, tag, d, indices):
    train.SEED = seed
    m, layers, _count, sha, x, y, ids, norm = setup(depth, seed)
    meta = read(d / "meta.json")
    assert sha == meta["checkpoint"] and meta["seed"] == seed and depth == meta["net"]
    with np.load(d / "ids.npz") as z:
        assert all(np.array_equal(ids[k], z[k]) for k in ids)
    order = np.concatenate(
        [ids[k].ravel() for k in ("search", "diagnostic", "validation")]
    )
    assert len(np.unique(order)) == 10000
    inputs = norm(x[order]).split(125)
    labels = y[order]
    ps = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
    bank = train.bank(depth, "G21")
    weights = bank + [[0, j / 10, (10 - j) / 10] for j in (1, 3, 5, 7, 9)]
    virtual = copy.deepcopy(m).eval()
    for i in indices:
        start = time.monotonic()
        r = ps[i]
        assert r["period"] == i + 1 and r["search_index"] == r["diagnostic_index"] == 0
        ck = torch.load(
            d / f"checkpoints/epoch_{5 + i}.pt", map_location="cpu", weights_only=True
        )
        m.load_state_dict(ck["model"])
        removed = set(ck["selected"])
        assert removed == {v for a in ps[:i] for v in a["chosen"]}
        with np.load(d / f"scores/{i:03d}.npz") as f:
            assert sorted(f["used"]) == sorted(removed)
            z = f["z"]
        # Reproduce BN buffers seen by the virtual evaluator on a transient copy.
        xx, _ = train.augment(
            x, y, torch.tensor(ids["train"], device="cuda"), 5 + i, norm
        )
        m.train()(xx[: 128 if depth == 56 else 64])
        m.eval()
        del xx
        plans = [train.choose(z, w, layers, removed, r["quota"]) for w in weights]
        assert all(
            list(train.choose(z, w, layers, removed, r["quota"])) == r["sets"][j]["ids"]
            for j, w in zip(r["map"], meta["weights"])
        )
        orig = {tuple(v["ids"]): v for v in r["sets"]}
        unique = list(dict.fromkeys([(), *plans]))
        losses = []
        accuracies = []
        errors = []
        for plan in unique:
            virtual.load_state_dict(m.state_dict())
            mask(virtual, layers, plan)
            logits = torch.cat([virtual(b) for b in inputs])
            ce = (
                train.cross_entropy(logits, labels, reduction="none")
                .reshape(80, 125)
                .mean(1)
                .cpu()
                .numpy()
            )
            assert np.isfinite(ce).all()
            if not plan:
                errors.append(np.max(np.abs(ce[40:44] - r["base"])))
            if plan in orig:
                errors.append(np.max(np.abs(ce[40:44] - orig[plan]["held"])))
                if orig[plan]["search"] is not None:
                    errors.append(np.max(np.abs(ce[:4] - orig[plan]["search"])))
            if max(errors) > 1e-5:
                raise AssertionError(
                    (depth, seed, tag, i, plan, max(errors), ce[40:44], r["base"])
                )
            losses.append(ce.tolist())
            accuracies.append(
                (logits.argmax(1) == labels).reshape(20, 500).sum(1).tolist()
            )
        row = {
            "depth": depth,
            "seed": seed,
            "tag": tag,
            "period": i + 1,
            "quota": r["quota"],
            "source": str(d),
            "original_weights": meta["weights"],
            "weights": weights,
            "plans": unique,
            "mapping": [unique.index(p) for p in plans],
            "losses": losses,
            "correct": accuracies,
            "checks": len(errors),
            "error": float(max(errors)),
            "seconds": time.monotonic() - start,
        }
        out = Path(f"{depth}_{seed}_{tag}_{i + 1:03d}.json")
        out.with_suffix(".tmp").write_text(json.dumps(row, allow_nan=False))
        out.with_suffix(".tmp").replace(out)
        print(out, len(unique), max(errors), row["seconds"], flush=True)


if __name__ == "__main__":
    assert __debug__
    jobs = read(Path("jobs.json"))
    for depth, seed, tag, path, indices in jobs[int(sys.argv[1])]:
        run(depth, seed, tag, Path(path), indices)
