"""Verify exported state_dict files under the original AdaMCF runtime."""

import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from pretrain_origin import base, dataset, model, paths, save, sha


@torch.inference_mode()
def verify(label):
    path = paths["best"] if label == "current" else Path(label + "_compatible.pth")
    m = model(base, 110)
    d = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    m.load_state_dict(d, strict=True)
    m.eval()
    params = []
    for name, mod in m.named_modules():
        if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Conv2d, torch.nn.Linear)):
            for field, v in itertools.chain(
                mod.named_parameters(), mod.named_buffers()
            ):
                t = v.double().flatten().numpy()
                params.append(
                    {
                        "label": label,
                        "layer": name,
                        "module": type(mod).__name__,
                        "field": field,
                        "n": len(t),
                        "mean": t.mean(),
                        "std": t.std(),
                        "p01": np.percentile(t, 1),
                        "p10": np.percentile(t, 10),
                        "p50": np.median(t),
                        "p90": np.percentile(t, 90),
                        "p99": np.percentile(t, 99),
                        "abs_median": np.median(abs(t)),
                        "rms": np.sqrt(np.mean(t * t)),
                        "zero": int(sum(t == 0)),
                        "tiny": int(sum(abs(t) < 1e-6)),
                    }
                )
    save(label + "_parameters", params)
    m.cuda()
    x, y = dataset()
    means, stds = (
        ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
        if label == "img"
        else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    )
    mean, std = [
        torch.tensor(v, device="cuda")[None, :, None, None] for v in (means, stds)
    ]
    out = []
    for batch in [64, 250]:
        features = {}
        hooks = []

        def collect(name, z, features=features):
            a = z.relu()
            if name not in features:
                features[name] = torch.zeros(3, z.size(1), device=z.device)
            f = features[name]
            f[0] = torch.maximum(f[0], a.amax((0, 2, 3)))
            f[1] += (a > 0).float().mean((0, 2, 3)) * len(z)
            f[2] += a.square().mean((0, 2, 3)) * len(z)

        if batch == 250:
            hooks = [
                b.register_forward_hook(lambda mod, z, v, n=n: collect(n, v))
                for n, b in m.named_modules()
                if isinstance(b, torch.nn.BatchNorm2d)
            ]

        def predict(z):
            a = (
                torch.as_tensor(z, device="cuda")
                .permute(0, 3, 1, 2)
                .contiguous()
                .float()
                / 255
            )
            return m((a - mean) / std).cpu()

        pred = torch.cat([predict(x[i : i + batch]) for i in range(0, len(x), batch)])
        for h in hooks:
            h.remove()
        if features:
            values = []
            for name, z in features.items():
                peak, positive, rms = z.cpu().numpy()
                for j in range(len(peak)):
                    values.append(
                        {
                            "label": label,
                            "layer": name,
                            "channel": j,
                            "bn_peak_positive": peak[j],
                            "positive": positive[j] / len(x),
                            "positive_rms": np.sqrt(rms[j] / len(x)),
                        }
                    )
            assert len(features) == 111
            save(label + "_bn_response", values)
        out.append(
            {
                "label": label,
                "batch": batch,
                "sha": sha(path),
                "torch_version": torch.__version__,
                "correct": int(sum(pred.argmax(1).numpy() == y)),
                "loss": torch.nn.functional.cross_entropy(
                    pred, torch.as_tensor(y)
                ).item(),
            }
        )
    print(out)
    save(label + "_verify", out)


if __name__ == "__main__":
    verify(sys.argv[1])
