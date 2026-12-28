"""Rebuild compact widths by slicing the Option B residual network, without fine-tuning."""

import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from frozen_three import base, dataset, files, hashes, layers, model, sha


def compact(m, plan):
    drop = set(plan)
    net = copy.deepcopy(m)
    keep = {
        name: [i for i in range(g["size"]) if g["start"] + i not in drop]
        for g in layers
        for name in g["names"]
    }
    mac = 0

    def conv(name, inputs, outputs, side):
        nonlocal mac
        layer = net.get_submodule(name)
        layer.weight = torch.nn.Parameter(
            layer.weight[outputs][:, inputs].contiguous(), requires_grad=False
        )
        layer.in_channels = len(inputs)
        layer.out_channels = len(outputs)
        mac += layer.weight.numel() * side**2

    def bn(name, outputs):
        mod = net.get_submodule(name)
        for key in ["weight", "bias"]:
            setattr(
                mod,
                key,
                torch.nn.Parameter(getattr(mod, key)[outputs], requires_grad=False),
            )
        mod.running_mean = mod.running_mean[outputs]
        mod.running_var = mod.running_var[outputs]
        mod.num_features = len(outputs)

    prev = keep["conv1.weight"]
    conv("conv1", [0, 1, 2], prev, 32)
    bn("bn1", prev)
    for j in range(1, 4):
        side = 32 // 2 ** (j - 1)
        for i in range(18):
            n = f"layer{j}.{i}."
            mid = keep[n + "conv1.weight"]
            end = keep[n + "conv2.weight"]
            conv(n + "conv1", prev, mid, side)
            bn(n + "bn1", mid)
            conv(n + "conv2", mid, end, side)
            bn(n + "bn2", end)
            if i == 0 and j != 1:
                assert keep[n + "shortcut.0.weight"] == end
                conv(n + "shortcut.0", prev, end, side)
                bn(n + "shortcut.1", end)
            else:
                assert prev == end
            prev = end
    net.linear.weight = torch.nn.Parameter(
        net.linear.weight[:, prev].contiguous(), requires_grad=False
    )
    net.linear.in_features = len(prev)
    mac += net.linear.weight.numel()
    return net, mac, sum(p.numel() for p in net.parameters())


@torch.inference_mode()
def main(worker):
    jobs = defaultdict(set)
    for r in json.loads(Path("locked.json").read_text()):
        jobs[r["label"], tuple(r["plan"])].add(r["policy"])
    raw, labels = dataset(train=False)
    for label in sys.argv[2:] or ["P2", "P1", "P0"]:
        j = int(label[-1])
        assert sha(files[j]) == hashes[j]
        m = model(base, 110)
        m.load_state_dict(
            torch.load(files[j], map_location="cpu", weights_only=True)["state_dict"]
        )
        m.eval()
        mean, std = (
            ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
            if j == 2
            else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
        )
        mean, std = [
            torch.tensor(v, device="cuda")[None, :, None, None] for v in [mean, std]
        ]
        x = (
            torch.as_tensor(raw, device="cuda").permute(0, 3, 1, 2).contiguous().float()
            / 255
            - mean
        ) / std
        y = torch.as_tensor(labels, device="cuda")

        def measure(net, x=x, y=y):
            pred = torch.cat([net(batch) for batch in x.split(250)])
            return float(torch.nn.functional.cross_entropy(pred, y)), int(
                (pred.argmax(1) == y).sum()
            )

        with open(f"compact_{label}_{worker}.jsonl", "x") as f:
            entries = [()] + sorted(plan for a, plan in jobs if a == label)[worker::4]
            for plan in entries:
                net, mac, n = compact(m, plan)
                net.cuda()
                if not plan:
                    assert (mac, n) == (253155584, 1736564)
                mask = copy.deepcopy(m)
                params = dict(mask.named_parameters())
                for g in layers:
                    ids = [
                        i - g["start"]
                        for i in plan
                        if g["start"] <= i < g["start"] + g["size"]
                    ]
                    if ids:
                        for k in g["names"]:
                            params[k][ids] = 0
                mask.cuda()
                err = (mask(x[:125]) - net(x[:125])).abs().max().item()
                if err >= 0.02:
                    sample = x[:125].double()
                    exact = (
                        (mask.double()(sample) - net.double()(sample))
                        .abs()
                        .max()
                        .item()
                    )
                    print(
                        "double verification", label, len(plan), err, exact, flush=True
                    )
                    assert exact < 1e-7, (err, exact)
                    net.float()
                loss, correct = measure(net)
                f.write(
                    json.dumps(
                        {
                            "label": label,
                            "plan": plan,
                            "mac": mac,
                            "params": n,
                            "err": err,
                            "test_ce": loss,
                            "test_acc": correct / 100,
                        }
                    )
                    + "\n"
                )
                f.flush()
            print(label, len(entries), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
