"""Collect frozen window checks and evaluate unique physical plans."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(name):
    jobs = []
    for i in range(4):
        with open(f"{name}{i}.log", "x") as log:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-u", name + ".py", str(i)],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
    while any(p.poll() is None for p in jobs):
        with open("progress.log", "a") as f:
            print(time.time(), name, [p.poll() for p in jobs], file=f)
        time.sleep(10)
    assert all(p.returncode == 0 for p in jobs)


if __name__ == "__main__":
    run("transfer_windows")
    rows = [
        r for i in range(4) for r in json.loads(Path(f"windows{i}.json").read_text())
    ]
    assert len(rows) == 200
    Path("locked.json").write_text(json.dumps(rows))
    run("frozen_compact")
    Path("done").write_text("ok")
