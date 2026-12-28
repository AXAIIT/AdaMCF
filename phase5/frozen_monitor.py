"""Collect frozen runs, lock policies, evaluate compact models once, log progress."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from frozen_policies import lock


def monitor(script, tag):
    jobs = []
    for worker in range(4):
        with open(f"{tag}{worker}.log", "x") as log:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-u", script, str(worker)],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(worker)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
    while any(p.poll() is None for p in jobs):
        with open("events.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "stage": tag,
                        "time": time.time(),
                        "counts": {
                            p.name: sum(1 for _ in p.open())
                            for p in Path(".").glob(
                                "P*.jsonl" if tag == "search" else "compact_*.jsonl"
                            )
                        },
                    }
                )
                + "\n"
            )
        time.sleep(12)
    assert all(p.returncode == 0 for p in jobs), [p.returncode for p in jobs]


if __name__ == "__main__":
    if "--attach" in sys.argv:
        while not Path("status").exists():
            time.sleep(8)
        assert Path("status").read_text().split() == ["0"] * 4
    else:
        monitor("frozen_three.py", "search")
    lock()
    monitor("frozen_compact.py", "compact")
    Path("done").write_text("success")
