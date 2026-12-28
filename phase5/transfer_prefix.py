"""Calculate exact first divergence with the original selector. A prefix index is not a training period."""

import importlib.util
import json
from pathlib import Path

import numpy as np
from transfer_analysis import Data, family, large, models, seeds, write

root = Path(__file__).resolve().parent
path = root.parent / "only_train_once/optimizer/selection.py"
if not path.exists():
    path = root / "selection.py"
spec = importlib.util.spec_from_file_location("selector", path)
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)
layers = json.loads(Path("layout.json").read_text())["layers"]
groups = [{"global_start_idx": g["start"], "num_groups": g["size"]} for g in layers]


def main():
    d = Data()
    first = []
    diff = []
    audit = []
    for m in models:
        for s in seeds:
            z = np.load(f"{m}_{s}.npz")
            raw = z["raw"]
            x = raw / (
                np.sqrt(
                    np.sum(raw * raw, axis=1, keepdims=True, dtype=np.float64) + 1e-8
                )
                + 1e-8
            )
            seq = []
            for i, name in enumerate(d.names):
                qref = d.rows[m, s, 11][i]
                v = np.sum(x * np.array(qref["alpha"])[:, None], axis=0).astype("f4")
                full = selector.select(v, groups, [], 426, 1).selected
                for q in (10, 11, *large):
                    assert sorted(full[:q]) == d.rows[m, s, q][i]["plan"]
                seq.append(full)
                pos = next(
                    (j + 1 for j, (a, b) in enumerate(zip(seq[0], full)) if a != b),
                    None,
                )
                first.append(
                    {
                        "model": m,
                        "seed": s,
                        "rule": name,
                        "family": family(name),
                        "first": pos,
                    }
                )
            for q in range(1, 427):
                plans = [tuple(sorted(v[:q])) for v in seq]
                diff.append(
                    {
                        "model": m,
                        "seed": s,
                        "q": q,
                        "unique": len(set(plans)),
                        "mix": len(set(plans[:53])),
                        "changed": sum(p != plans[0] for p in plans),
                    }
                )
            for q in large:
                i = d.pick((m, s, q), range(58))
                for k in [10, 11]:
                    p = seq[i][:k]
                    u = seq[0][:k]
                    audit.append(
                        {
                            "model": m,
                            "seed": s,
                            "source": q,
                            "target": k,
                            "rule": d.names[i],
                            "same": int(set(p) == set(u)),
                            "added": str(sorted(set(p) - set(u))),
                            "saved": str(sorted(set(u) - set(p))),
                            "prefix": str(p),
                            "first": first[-58 + i]["first"],
                        }
                    )
    write("first_divergence", first)
    write("prefix_curve", diff)
    write("prefix_audit", audit)


if __name__ == "__main__":
    main()
