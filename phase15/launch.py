import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

base = Path("/workspace/OTOv2_v2/experiments")


def locate(pattern):
    matches = list(base.glob(pattern))
    assert len(matches) == 1, (pattern, matches)
    return matches[0]


paths = []
for depth in (110, 56):
    for a in ["G21", "C", "S"]:
        paths.append((depth, 42, a, locate(f"adamcf_phase11/*/run/full/{depth}/{a}")))
for tag, suffix in {
    "CF": "natural56/*/first",
    "SF": "natural56/*/extra",
    "CP": "params56/*/first",
    "SP": "params56/*/second",
}.items():
    paths.append((56, 42, tag, locate("adamcf_" + suffix + "/run/full/" + tag[0])))
for seed in (0, 1, 2, 123):
    for tag in ("G21", "CF", "SF", "CP", "SP"):
        paths.append(
            (56, seed, tag, locate(f"adamcf_repeat56/*/run/full/{seed}_{tag}"))
        )
jobs = [[] for _ in range(4)]
load = [0] * 4
for dep, seed, tag, d in paths:
    for i in (0, 50):
        ix = list(range(i, i + 50, 10))[::-1]
        for k in ix:
            assert (d / f"checkpoints/epoch_{k + 5}.pt").exists()
        gpu = load.index(min(load))
        jobs[gpu].append((dep, seed, tag, str(d), ix))
        load[gpu] += dep
assert len(paths) == 30 and not Path("status").exists()
Path("jobs.json").write_text(json.dumps(jobs))


def worker(gpu):
    with open(f"gpu{gpu}.log", "w") as out:
        return subprocess.call(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("freeze.py").resolve()),
                str(gpu),
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
            ),
        )


Path("status").write_text("RUNNING")
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    tasks = [pool.submit(worker, i) for i in range(4)]
    while True:
        results = [t.result() if t.done() else None for t in tasks]
        n = len(list(Path().glob("*_*_*.json")))
        with open("monitor.jsonl", "a") as f:
            print(
                json.dumps(
                    {
                        "time": time.time(),
                        "states": n,
                        "results": results,
                        "gpus": subprocess.getoutput(
                            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader"
                        ),
                    }
                ),
                file=f,
            )
        if None not in results:
            break
        time.sleep(30)
Path("status").write_text("PASSED" if n == 300 and not any(results) else "FAILED")
