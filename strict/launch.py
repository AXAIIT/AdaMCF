"""Run once inside an isolated directory with the prepared plans."""

import os
import subprocess
import sys
import time
from pathlib import Path

from guard import authorize

authorize()
Path("measured").mkdir()


def status(s):
    Path("status.tmp").write_text(s)
    Path("status.tmp").replace("status")


status("FROZEN")
jobs = []
try:
    for i in range(4):
        with open(f"worker{i}.log", "w") as out:
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).with_name("frozen.py")),
                        "--strict-offline",
                        str(i),
                    ],
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(i),
                        OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="1",
                    ),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            )
    while any(p.poll() is None for p in jobs):
        print(time.time(), len(list(Path("measured").glob("*.json"))), flush=True)
        time.sleep(10)
    assert all(p.returncode == 0 for p in jobs)
    assert {p.name for p in Path("plans").glob("*.json")} == {
        p.name for p in Path("measured").glob("*.json")
    }
    status("PASSED")
except BaseException:
    status("FAILED")
    raise
