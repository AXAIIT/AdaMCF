import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

queues = ["DA", "EB", "F", "C"]


def worker(gpu):
    for arm in queues[gpu]:
        d = Path(arm)
        d.mkdir()
        with (d / "console.log").open("w") as f:
            p = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("refit.py").resolve()),
                    arm,
                ],
                cwd=d,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    OMP_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="1",
                ),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            if p.returncode:
                return arm
    return "ok"


assert not Path("status").exists()
Path("status").write_text("RUNNING")
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    tasks = [pool.submit(worker, i) for i in range(4)]
    while True:
        states = [t.result() if t.done() else None for t in tasks]
        counts = {
            a: len((Path(a) / "epochs.jsonl").read_bytes().splitlines())
            if (Path(a) / "epochs.jsonl").exists()
            else 0
            for a in "ABCDEF"
        }
        with open("monitor.jsonl", "a") as f:
            print(
                json.dumps(
                    {
                        "time": time.time(),
                        "epochs": counts,
                        "results": states,
                        "gpu": subprocess.getoutput(
                            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader"
                        ),
                    }
                ),
                file=f,
            )
        if None not in states:
            break
        time.sleep(60)
Path("status").write_text(
    "PASSED" if states == ["ok"] * 4 and min(counts.values()) == 200 else "FAILED"
)
