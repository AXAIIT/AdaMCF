"""Export original scalar records. Run in UniPruning310."""

import csv
import math
from datetime import UTC, datetime
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p = Path("/workspace/OTOv2_v2/test/Ablation/resnet110_cifar100/model/logs")
e = EventAccumulator(str(p))
e.Reload()
tags = e.Tags()["scalars"]
data = {tag: e.Scalars(tag) for tag in tags}
assert all([v.step for v in values] == list(range(200)) for values in data.values())
with open("pretrain_events.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "utc", *tags])
    for j in range(200):
        assert (
            abs(data["LR"][j].value - 0.05 * (1 + math.cos(math.pi * (j + 1) / 200)))
            < 1e-7
        )
        w.writerow(
            [
                j + 1,
                datetime.fromtimestamp(data["LR"][j].wall_time, UTC).isoformat(),
                *[data[k][j].value for k in tags],
            ]
        )
