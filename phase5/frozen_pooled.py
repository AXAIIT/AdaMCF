"""Use all search samples to choose a single static rule per budget; never access test labels."""

import json
from pathlib import Path

import numpy as np
from frozen_policies import load, models, pools, score, seeds

rows = []
for label in models:
    d = load(label)
    for q, t in d.items():
        pool = pools(t[101])["expanded"]
        for name, qs in [("pooled", [q]), ("global", list(d))]:
            k = min(
                pool,
                key=lambda key: np.mean(
                    [score(d[budget][s][key]) for budget in qs for s in seeds]
                ),
            )
            for s in seeds:
                rows.append(
                    {
                        "label": label,
                        "seed": s,
                        "budget": q,
                        "policy": name,
                        "rule": k,
                        "plan": t[s][k]["plan"],
                    }
                )
Path("pooled.json").write_text(json.dumps(rows))
existing = {
    (r["label"], tuple(r["plan"]))
    for p in ["../locked.json", "../secondary/secondary.json"]
    for r in json.loads(Path(p).read_text())
}
Path("locked.json").write_text(
    json.dumps([r for r in rows if (r["label"], tuple(r["plan"])) not in existing])
)
