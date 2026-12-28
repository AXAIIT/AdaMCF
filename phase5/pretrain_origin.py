"""Frozen CIFAR checkpoint inspection. Run on the OTO host with shard 0..4."""

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10, CIFAR100

root = Path("/workspace/OTOv2_v2")
base = root / "test/Ablation/resnet110_cifar100"
alt = base.parent / "resnet56_cifar100"
ten = root / "test/pretrain_resnet110_cifar10"
paths = {
    "best": base / "model/best_model.pth",
    "last": base / "model/last_checkpoint.pth",
    "r56": alt / "model/best.pth",
    "c10": ten / "model/resnet110_best.pth",
    "old10": ten / "model/resnet110-1d1ed7c2.th",
}
paths.update(
    {
        f"snap{i}": base / f"model_snapshots/chkpt_epoch_{i}.pth"
        for i in (10, 30, 60, 90, 120)
    }
)
paths["candidate"] = (
    root
    / "test/motivation_fig1_spatial_temporal/outputs/spatial_periods/run_20260713_133136/best_candidate_checkpoint.pth"
)
torch.set_num_threads(2)


class TensorTransform:
    # Inert placeholder for a legacy optimizer enum. No optimizer is instantiated.
    def __init__(self, value):
        self.value = value


TensorTransform.__module__ = "only_train_once.transform.tensor_transform"


def load(p):
    with torch.serialization.safe_globals(
        [
            TensorTransform,
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("int64")),
        ]
    ):
        return torch.load(p, map_location="cpu", weights_only=True)


def model(directory, depth):
    spec = importlib.util.spec_from_file_location(
        "frozen_model", directory / "model/model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, f"resnet{depth}")()


def save(name, rows):
    with Path(name + ".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rms(v):
    return v.double().square().flatten(1).mean(1).sqrt().numpy()


def dataset(ten=False, train=False):
    ds = (CIFAR10 if ten else CIFAR100)(
        "/workspace/data/cifar10" if ten else "/workspace/data/cifar100",
        train=train,
        download=False,
    )
    return ds.data, np.array(ds.targets)


@torch.inference_mode()
def evaluate(m, data, label, split, is10):
    x, y = data
    blocks = [
        (stage, j + 1, b)
        for stage in (1, 2, 3)
        for j, b in enumerate(getattr(m, f"layer{stage}"))
    ]
    stats = []
    hooks = []
    for stage, j, b in blocks:
        width = b.conv1.out_channels
        stat = torch.zeros((6, width), device="cuda")
        stat[0:2] = -torch.inf
        stat[2] = torch.inf

        def hook(mod, inp, out, stat=stat):
            u = inp[0]
            dims = (0, 2, 3)
            stat[0] = torch.maximum(stat[0], out.amax(dims))
            stat[1] = torch.maximum(stat[1], u.amax(dims))
            stat[2] = torch.minimum(stat[2], u.amin(dims))
            stat[3] += u.square().mean(dims) * len(u)
            stat[4] += (out > 0).float().mean(dims) * len(u)
            stat[5] += out.relu().square().mean(dims) * len(u)

        hooks.append(b.bn1.register_forward_hook(hook))
        stats.append(stat)
    means, stds = (
        ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
        if is10
        else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    )
    mean, std = [
        torch.tensor(v, device="cuda")[None, :, None, None] for v in (means, stds)
    ]
    preds = []
    for i in range(0, len(x), 250):
        z = (
            torch.as_tensor(x[i : i + 250], device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 255
        )
        preds.append(m((z - mean) / std).cpu())
    for h in hooks:
        h.remove()
    logits = torch.cat(preds)
    acc = 100 * np.mean(logits.argmax(1).numpy() == y)
    summary = {
        "label": label,
        "split": split,
        "n": len(y),
        "top1": acc if logits.shape[1] > int(y.max()) else None,
        "ce": torch.nn.functional.cross_entropy(logits, torch.as_tensor(y)).item()
        if logits.shape[1] > int(y.max())
        else None,
    }
    rows = []
    for (stage, j, b), st in zip(blocks, stats):
        bn = b.bn1
        gamma, beta, mu, var = [
            p.cpu().double().numpy()
            for p in (bn.weight, bn.bias, bn.running_mean, bn.running_var)
        ]
        peak, hi, lo, sq, positive, post = st.cpu().double().numpy()
        sigma = np.sqrt(var + bn.eps)
        zmax = (hi - mu) / sigma
        zmin = (lo - mu) / sigma
        gain = gamma / sigma
        offset = beta - gain * mu
        signal = np.maximum(zmax * gamma, zmin * gamma)
        w = rms(b.conv1.weight.cpu())
        outgoing = rms(b.conv2.weight.cpu().transpose(0, 1))
        for c in range(len(peak)):
            rows.append(
                {
                    "label": label,
                    "split": split,
                    "stage": stage,
                    "block": j,
                    "channel": c,
                    "w": w[c],
                    "outgoing": outgoing[c],
                    "gamma": gamma[c],
                    "beta": beta[c],
                    "mu": mu[c],
                    "var": var[c],
                    "gain": gain[c],
                    "offset": offset[c],
                    "input_rms": np.sqrt(sq[c] / len(x)),
                    "bn_no_beta": signal[c],
                    "bn_unit_gamma": zmax[c] + beta[c],
                    "standardized_max": zmax[c],
                    "bn_max": peak[c],
                    "positive": positive[c] / len(x),
                    "relu_rms": np.sqrt(post[c] / len(x)),
                    "inactive": int(peak[c] <= 0),
                }
            )
    for k in (1, 2, 3):
        q = [v for v in rows if v["stage"] == k]
        summary[f"s{k}"] = len(q)
        summary[f"off{k}"] = sum(v["inactive"] for v in q)
        summary[f"empty{k}"] = sum(
            all(v["inactive"] for v in q if v["block"] == j)
            for j in {v["block"] for v in q}
        )
    print(summary, flush=True)
    return summary, rows


def main(shard):
    tr = dataset(train=True)
    ids = np.load(
        next(root.glob("experiments/adamcf_phase5/runs/2026*/search/101/E/ids.npz"))
    )["validation"]
    val = tuple(v[ids] for v in tr)
    test = dataset()
    for label in [
        ["best"],
        ["last", "snap10", "snap30"],
        ["r56", "snap60", "snap90"],
        ["c10", "snap120", "candidate"],
        ["old10"],
    ][shard]:
        path = paths[label]
        ck = load(path)
        d = ck.get("state_dict", ck.get("model", ck.get("net")))
        sd = {k.removeprefix("module."): v for k, v in d.items()}
        directory = {"r56": alt, "c10": ten, "old10": ten}.get(label, base)
        m = model(directory, 56 if label == "r56" else 110)
        m.load_state_dict(sd, strict=True)
        m.cuda().eval()
        groups = ck.get("optimizer", {}).get("param_groups", [])
        cfg = (
            {
                k: groups[0].get(k)
                for k in ["lr", "initial_lr", "momentum", "weight_decay", "nesterov"]
            }
            if groups
            else {}
        )
        meta = {
            "label": label,
            "path": str(path),
            "sha": sha(path),
            "model_sha": sha(directory / "model/model.py"),
            "epoch": ck.get("epoch"),
            "best": ck.get("best_acc", ck.get("acc", ck.get("best_prec1"))),
            "keys": list(ck),
            "num_batches": sd["bn1.num_batches_tracked"].item()
            if "bn1.num_batches_tracked" in sd
            else None,
            "pruned": sum(len(g.get("pruned_idxes", [])) for g in groups),
            "period": ck.get("period"),
            "opt": cfg,
            "params": sum(p.numel() for p in m.parameters()),
        }
        Path(label + ".json").write_text(json.dumps(meta, indent=2))
        splits = {"val": val, "test": test}
        if label == "best":
            splits["train"] = tr
        if label in ("c10", "old10"):
            splits = {"val": val, "native_test": dataset(ten=True)}
        res = []
        detail = []
        for split, data in splits.items():
            record, rows = evaluate(m, data, label, split, split == "native_test")
            res.append(record)
            detail.extend(rows)
        save(label + "_metrics", res)
        save(label + "_channels", detail)


if __name__ == "__main__":
    main(int(sys.argv[1]))
