import torch
from torch import nn

"""Dense frozen comparisons. One process per GPU, no optimizer."""

import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "phase5"))
from pretrain_origin import base, dataset, model, root, sha, ten


def load(depth, seed=42):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    small = depth == 56
    blocks = 9 if small else 18
    ck = (
        ten.parent / "pretrain_resnet56_cifar10/model/resnet56-4bfd9763.th"
        if small
        else root / "experiments/adamcf_pretrain/public01/mit_compatible.pth"
    )
    assert sha(ck) == (
        "4bfd97631478d6b638d2764fd2baff3edb1d7d82252d54439343b6596b9b5367"
        if small
        else "b46e05872aceb7692da8e8787901d41d2e9eabdcfed7b3ac4c9da4960294dd86"
    )
    state = {
        k.removeprefix("module."): v
        for k, v in torch.load(ck, weights_only=True, map_location="cpu")[
            "state_dict"
        ].items()
    }
    m = model(ck.parent.parent if small else base, depth)
    # Legacy Option A checkpoint predates BN counters. Snapshot loaded buffers too.
    m.load_state_dict(state, strict=True)
    assert all(
        k.endswith("num_batches_tracked") for k in set(m.state_dict()) - set(state)
    )
    state = {k: v.clone() for k, v in m.state_dict().items()}
    m.cuda().eval()
    out = Path(".")
    out.mkdir(exist_ok=True)
    mu, std = (
        ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
        if small
        else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    )

    layers = []
    count = 0

    def layer(n, params, acts, start=None):
        nonlocal count
        if start is None:
            start = count
            count += n
        layers.append({"start": start, "size": n, "names": params, "acts": acts})

    for s, n in enumerate([16, 32, 64], 1):
        for j in range(blocks):
            k = f"layer{s}.{j}"
            layer(
                n,
                [k + t for t in [".conv1.weight", ".bn1.weight", ".bn1.bias"]],
                [k + ".bn1"],
            )
    internal = count
    for s, n in enumerate([16, 32, 64], 1):
        prefix = [f"layer{s}.{j}" for j in range(blocks)]
        pars = [
            k + t for k in prefix for t in [".conv2.weight", ".bn2.weight", ".bn2.bias"]
        ]
        if s == 1:
            pars += ["conv1.weight", "bn1.weight", "bn1.bias"]
        elif not small:
            pars += [
                prefix[0] + t
                for t in [
                    ".shortcut.0.weight",
                    ".shortcut.1.weight",
                    ".shortcut.1.bias",
                ]
            ]
        layer(n, pars, prefix, internal + (64 - n) // 2 if small else None)
    if small:
        count += 64
    params = dict(m.named_parameters())
    assert {k for g in layers for k in g["names"]} == {
        k for k in params if not k.startswith("linear.")
    }
    assert count == (1072 if small else 2128)
    return m, layers, count, ck, mu, std


def keep(g, used):
    return [j for j in range(g["size"]) if g["start"] + j not in used]


class Aligned(nn.Module):
    def __init__(self, left, right):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self, x):
        v = x[:, :, ::2, ::2]
        b, _, h, w = v.shape
        return torch.cat(
            [v.new_zeros(b, self.left, h, w), v, v.new_zeros(b, self.right, h, w)],
            dim=1,
        )


@torch.no_grad()
def mask(m, layers, removed):
    for g in layers:
        ix = [
            i - g["start"] for i in removed if g["start"] <= i < g["start"] + g["size"]
        ]
        if ix:
            for k in g["names"]:
                m.get_parameter(k)[ix] = 0


@torch.no_grad()
def compact(model, layers, used):
    m = copy.deepcopy(model)

    def conv(v, inp, out):
        v.weight = nn.Parameter(v.weight[out][:, inp].contiguous())
        v.in_channels = len(inp)
        v.out_channels = len(out)

    def bn(v, out):
        for name in ["weight", "bias"]:
            setattr(v, name, nn.Parameter(getattr(v, name)[out]))
        v.running_mean = v.running_mean[out]
        v.running_var = v.running_var[out]
        v.num_features = len(out)

    widths = [keep(g, used) for g in layers]
    assert all(widths)
    prev = widths[-3]
    conv(m.conv1, [0, 1, 2], prev)
    bn(m.bn1, prev)
    mid = iter(widths[:-3])
    for s in range(3):
        out = widths[-3 + s]
        for i, b in enumerate(getattr(m, "layer" + str(s + 1))):
            h = next(mid)
            conv(b.conv1, prev, h)
            bn(b.bn1, h)
            conv(b.conv2, h, out)
            bn(b.bn2, out)
            if s and i == 0:
                if isinstance(b.shortcut, nn.Sequential):
                    conv(b.shortcut[0], prev, out)
                    bn(b.shortcut[1], out)
                else:
                    offset = layers[-3 + s]["size"] // 4
                    targets = [v + offset for v in prev]
                    left = out.index(targets[0])
                    assert out[left : left + len(prev)] == targets
                    b.shortcut = Aligned(left, len(out) - left - len(prev))
            prev = out
    m.linear.weight = nn.Parameter(m.linear.weight[:, prev].contiguous())
    m.linear.in_features = len(prev)
    return m, widths


def setup(depth, seed=42):
    m, layers, count, ck, mu, std = load(depth, seed)
    data, y = dataset(ten=depth == 56, train=True)
    rng = np.random.default_rng(seed)
    nc = len(set(y))
    order = np.stack([rng.permutation(np.flatnonzero(y == k)) for k in range(nc)])
    tr, search, diag, val = np.split(
        order, [40000 // nc, 45000 // nc, 47500 // nc], axis=1
    )

    def chunks(a, n):
        return np.stack([rng.permutation(v.flatten()) for v in np.split(a, n, axis=1)])

    ids = {
        "train": tr.flatten(),
        "search": chunks(search, 10),
        "diagnostic": chunks(diag, 5),
        "validation": val.flatten(),
    }
    assert np.array_equal(
        np.sort(np.concatenate([v.flatten() for v in ids.values()])), np.arange(50000)
    )
    data = (
        torch.tensor(data, device="cuda").permute(0, 3, 1, 2).contiguous().float() / 255
    )
    return (
        m,
        layers,
        count,
        sha(ck),
        data,
        torch.tensor(y, device="cuda"),
        ids,
        lambda x: (
            (x - x.new_tensor(mu)[None, :, None, None])
            / x.new_tensor(std)[None, :, None, None]
        ),
    )


@torch.no_grad()
def check(m, c, x, y):
    def logits(net):
        return torch.cat([net(b) for b in x.split(125)])

    a, b = logits(m.eval()), logits(c.eval())
    err = (a - b).abs()
    n = int((a.argmax(1) != b.argmax(1)).sum())
    loss = abs(
        float(
            torch.nn.functional.cross_entropy(a, y)
            - torch.nn.functional.cross_entropy(b, y)
        )
    )
    res = {
        "max_abs": err.max().item(),
        "mean_abs": err.mean().item(),
        "different": n,
        "ce_gap": loss,
        "images": len(y),
    }
    sample = x[:125].double()
    fa = copy.deepcopy(m).double()(sample)
    fb = copy.deepcopy(c).double()(sample)
    res["fp64_max"] = float((fa - fb).abs().max())
    res["scale"] = float(a.abs().max())
    res["relative_l2"] = float(err.norm() / a.norm())
    print(res, flush=True)
    torch.testing.assert_close(fa, fb, rtol=1e-9, atol=1e-8)
    assert (
        torch.isfinite(err).all()
        and err.max() < 0.002
        and res["relative_l2"] < 1e-4
        and loss < 1e-4 * max(1, float(torch.nn.functional.cross_entropy(a, y)))
        and 100 * n / len(y) <= 0.05
    ), res
    return res


@torch.no_grad()
def gate():
    audit = []
    for depth in [56, 110]:
        m, layers, count, ck, data, y, ids, norm = setup(depth)
        ix = ids["validation"]
        rng = np.random.default_rng(42)
        internal = layers[-1]["start"] if depth == 56 else layers[-3]["start"]
        for label, used in [
            (
                "mixed",
                {
                    0,
                    2,
                    18,
                    70,
                    internal + 1,
                    internal + 10,
                    internal + 25,
                    internal + 35,
                    internal + 44,
                    internal + 56,
                },
            ),
            ("half", set(rng.choice(count, count // 2, replace=False).tolist())),
            (
                "asym",
                {internal + i for i in [0, 1, 2, 8, 9, 24, 27, 37, 40, 41, 42, 43, 63]},
            ),
        ]:
            c, widths = compact(m, layers, used)
            v = copy.deepcopy(m)
            mask(v, layers, used)
            res = check(v, c, norm(data[ix]), y[ix])
            audit.append(
                dict(
                    net=depth,
                    case=label,
                    checkpoint=ck,
                    used=sorted(used),
                    widths=widths,
                    **res,
                )
            )
            print(depth, label, res, flush=True)
    Path("gate.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    gate()
