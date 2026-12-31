"""Run exactly the missing strict arms. One experiment per subprocess."""

import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from budget56 import require

require()
seeds = [0, 1, 2, 123]
arms = ["G21", "A", "C", "S", "B"]
tasks = [(seed, arms[(i + j) % 5]) for j in range(5) for i, seed in enumerate(seeds)]
assert len(set(tasks)) == 20
jobs = queue.Queue()
stop = threading.Event()
base = Path(__file__).resolve().parent


def write(p, s):
    p = Path(p)
    temp = p.with_suffix(".tmp")
    temp.write_text(s)
    temp.replace(p)


def rows(d, key):
    p = d / (key + ".jsonl")
    if not p.exists():
        return []
    return [
        json.loads(v)
        for v in p.read_bytes().splitlines(keepends=True)
        if v.endswith(b"\n")
    ]


def snapshot():
    summary = {}
    for seed, arm in tasks:
        key = f"{seed}/{arm}"
        d = Path("full") / key
        if not (d / "status").exists():
            continue
        es = rows(d, "epochs")
        ft = [x["test"]["top1"] for x in es if x["stage"] == "ft"]
        p = rows(d, "periods")
        entry = {
            "status": (d / "status").read_text(),
            "gpu": (d / "gpu").read_text(),
            "prune": len(p),
            "changed": sum(r["changed_groups"] > 0 for r in p),
            "ft": len(ft),
            "best": max(ft, default=None),
            "latest": ft[-1] if ft else None,
        }
        for k in ["thop", "pruned", "final"]:
            if (d / (k + ".json")).exists():
                value = json.loads((d / (k + ".json")).read_bytes())
                entry[k] = value["pruned"] if k == "pruned" else value
        summary[key] = entry
    write("summary.json", json.dumps(summary, indent=2))
    with open("monitor.jsonl", "a") as f:
        print(
            json.dumps(
                {
                    "time": time.time(),
                    "data": summary,
                    "gpu": subprocess.getoutput(
                        "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader"
                    ),
                }
            ),
            file=f,
        )


def monitor():
    while not stop.wait(90):
        try:
            snapshot()
        except (
            OSError,
            ValueError,
            AssertionError,
            KeyError,
            subprocess.SubprocessError,
        ):
            traceback.print_exc()


def worker(gpu):
    while True:
        try:
            seed, arm = jobs.get_nowait()
        except queue.Empty:
            return
        d = Path("full") / str(seed) / arm
        d.mkdir(parents=True)
        write(d / "gpu", str(gpu))
        write(d / "status", "RUNNING")
        try:
            print(time.time(), gpu, seed, arm, "start", flush=True)
            with (d / "console.log").open("w") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(base / "train56.py"),
                        "--strict-train56",
                        arm,
                        "--seed",
                        str(seed),
                    ],
                    cwd=d,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(gpu),
                        OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="1",
                    ),
                    check=True,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            assert json.loads((d / "meta.json").read_bytes())["seed"] == seed
            ps = rows(d, "periods")
            assert len(ps) == 100 and all(x["verified"] for x in ps)
            ft = [x for x in rows(d, "epochs") if x["stage"] == "ft"]
            assert len(ft) == 300 and all(
                x["n"] == 50000 and x["steps"] == 391 for x in ft
            )
            th = json.loads((d / "thop.json").read_bytes())
            assert (
                abs(th["flops_cut"] - 51) <= 0.25 and abs(th["params_cut"] - 56) <= 0.25
            )
            assert (d / "final.json").exists()
            write(d / "status", "PASSED")
            print(time.time(), gpu, seed, arm, "done", flush=True)
        except (
            OSError,
            ValueError,
            AssertionError,
            KeyError,
            subprocess.SubprocessError,
        ):
            write(d / "status", "FAILED")
            traceback.print_exc()
            return


assert not Path("status").exists()
for task in tasks:
    jobs.put(task)
write("status", "RUNNING")
write("tasks.json", json.dumps(tasks))
t = threading.Thread(target=monitor)
t.start()
try:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
finally:
    stop.set()
    t.join()
    snapshot()
    good = all(
        (Path("full") / str(s) / a / "final.json").exists()
        and (Path("full") / str(s) / a / "status").read_text() == "PASSED"
        for s, a in tasks
    )
    write("status", "PASSED" if good else "FAILED")
