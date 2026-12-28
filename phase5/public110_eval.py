"""Frozen evaluation on OTO, PyTorch >=2.6. Keep public weights separate from the original."""

import re
import sys
from pathlib import Path

import numpy as np
import torch
from pretrain_origin import base, dataset, evaluate, model, paths, root, save, sha

hashes = {
    "mit": "75dc04faf468c078f1dfa010b51069fa3a8a4b91145379574e05c8e63e7441a9",
    "img": "983c611c3cd4236bb6f7f474855adbf002435feaaa04724c385386b8bd9bb952",
    "current": "29f2bc620445821855de5ba9ef920570a891191992a683babc05d84a7b669fb9",
}


def rename(label, k):
    if label == "current":
        return k
    if label == "mit":
        return k.replace(".downsample.", ".shortcut.").replace("fc.", "linear.")
    if k.startswith("output."):
        return k.replace("output.", "linear.")
    if k.startswith("features.init_block."):
        return k.replace("features.init_block.conv.", "conv1.").replace(
            "features.init_block.bn.", "bn1."
        )
    match = re.fullmatch(
        r"features\.stage([123])\.unit(\d+)\.(body\.conv[12]|identity_conv)\.(conv|bn)\.(.+)",
        k,
    )
    stage, unit, body, op, field = match.groups()
    module = (
        "shortcut." + str(int(op == "bn")) if body == "identity_conv" else op + body[-1]
    )
    return f"layer{stage}.{int(unit) - 1}.{module}.{field}"


def convert(label):
    p = paths["best"] if label == "current" else Path(label + ".pth")
    assert sha(p) == hashes[label]
    m = model(base, 110)
    target = m.state_dict()
    with torch.serialization.safe_globals(
        [
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("float64")),
        ]
    ):
        obj = torch.load(p, map_location="cpu", weights_only=True)
    source = obj.get("state_dict", obj.get("model", obj))
    sd = {}
    mapping = []
    for k, x in source.items():
        key = rename(label, k)
        assert (
            key not in sd
            and x.shape == target[key].shape
            and x.dtype == target[key].dtype
            and torch.isfinite(x).all()
        )
        sd[key] = x
        mapping.append({"source": k, "target": key, "elements": x.numel()})
    missing = set(target) - set(sd)
    assert len(missing) == (111 if label == "mit" else 0)
    for k in sorted(missing):
        assert k.endswith(".num_batches_tracked")
        sd[k] = torch.zeros_like(target[k])
        mapping.append({"source": "zero_counter", "target": k, "elements": 1})
    assert len(sd) == 668 and sum(x.numel() for x in m.parameters()) == 1736564
    save(label + "_mapping", mapping)
    m.load_state_dict(sd, strict=True)
    if label != "current":
        q = Path(label + "_compatible.pth")
        torch.save({"state_dict": m.state_dict()}, q)
        m.load_state_dict(
            torch.load(q, map_location="cpu", weights_only=True)["state_dict"],
            strict=True,
        )
        assert all(
            torch.equal(m.state_dict()[rename(label, k)], x) for k, x in source.items()
        )
    print(
        label,
        "source",
        len(source),
        "added",
        len(missing),
        "epoch",
        obj.get("epoch"),
        "acc",
        obj.get("accuracy"),
        flush=True,
    )
    return m.cuda().eval()


@torch.inference_mode()
def ablate(m, data, label, alt):
    means, stds = (
        ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
        if alt
        else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    )
    mean, std = [
        torch.tensor(v, device="cuda")[None, :, None, None] for v in (means, stds)
    ]
    x, y = data
    batches = [
        (
            torch.as_tensor(z, device="cuda").permute(0, 3, 1, 2).contiguous().float()
            / 255
            - mean
        )
        / std
        for z in np.split(x, 40)
    ]

    def predict():
        return torch.cat([m(v) for v in batches]).cpu()

    ref = predict()
    out = []
    for mode in [
        "base",
        "15_empty_blocks",
        "16_singleton_blocks",
        "other3",
        "B01",
        "B04",
        "B05",
    ]:
        idx = {
            "base": [],
            "15_empty_blocks": [j for j in range(18) if j not in (0, 3, 4)],
            "16_singleton_blocks": [j for j in range(18) if j not in (0, 4)],
            "other3": [0, 3, 4],
            "B01": [0],
            "B04": [3],
            "B05": [4],
        }[mode]
        hooks = [
            m.layer1[j].conv2.register_forward_pre_hook(
                lambda mod, z: (torch.zeros_like(z[0]),)
            )
            for j in idx
        ]
        pred = predict() if hooks else ref
        for h in hooks:
            h.remove()
        out.append(
            {
                "label": label,
                "mode": mode,
                "top1": 100 * np.mean(pred.argmax(1).numpy() == y),
                "ce": torch.nn.functional.cross_entropy(
                    pred, torch.as_tensor(y)
                ).item(),
                "flips": int((pred.argmax(1) != ref.argmax(1)).sum()),
            }
        )
    save(label + "_ablation", out)


def main(label):
    m = convert(label)
    tr = dataset(train=True)
    test = dataset()
    ids = np.load(
        next(root.glob("experiments/adamcf_phase5/runs/2026*/search/101/E/ids.npz"))
    )["validation"]
    val = tuple(v[ids] for v in tr)
    metrics = []
    channels = []
    for split, data, alt in [
        ("test", test, False),
        ("val", val, False),
        ("alternate", test, True),
        ("train_native", tr, label == "img"),
    ]:
        row, c = evaluate(m, data, label, split, alt)
        metrics.append(row)
        channels += c
        save(label + "_metrics", metrics)
        save(label + "_channels", channels)
    ablate(m, test, label, label == "img")


if __name__ == "__main__":
    main(sys.argv[1])
