"""One independent smoke gate and full trial per GPU. Run in a new directory."""

import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "phase11"))
import functools
import operator

from run import rows, write

queues = [
    ["110_A", "110_B"],
    ["110_D", "56_A"],
    ["110_F", "56_E", "56_B"],
    ["110_E", "56_D", "56_F"],
]
jobs = functools.reduce(operator.iadd, queues, [])
assignments = {j: 536 if j.startswith("56") else 1064 for j in jobs}


def summary():
    data = {}
    for job in jobs:
        d = Path("full") / job
        if not d.exists():
            d = Path("smoke") / job
        if not d.exists():
            continue
        hist = rows(d / "epochs.jsonl")
        ft = [e["test"]["top1"] for e in hist if e["stage"] == "ft"]
        data[job] = {
            "mode": d.parent.name,
            "status": (d / "status").read_text()
            if (d / "status").exists()
            else "starting",
            "epochs": len(hist),
            "ft": len(ft),
            "best": max(ft, default=None),
            "latest": ft[-1] if ft else None,
        }
        for key in ["thop", "pruned", "final"]:
            if (d / (key + ".json")).exists():
                obj = json.loads((d / (key + ".json")).read_bytes())
                data[job][key] = obj["pruned"] if key == "pruned" else obj
        ps = rows(d / "periods.jsonl")
        data[job].update(
            periods=len(ps),
            decision_s=sum(t["decision_s"] for t in ps),
            fw=sum(t["search_fw"] for t in ps),
        )
    write("summary.json", json.dumps(data, indent=2))
    with open("monitor.jsonl", "a") as out:
        print(
            json.dumps(
                {
                    "time": time.time(),
                    "data": data,
                    "gpu": subprocess.getoutput(
                        "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader"
                    ),
                }
            ),
            file=out,
        )


def run(gpu, job):
    depth, arm = job.split("_")
    for mode in ["smoke", "full"]:
        d = Path(mode) / job
        d.mkdir(parents=True)
        write(d / "status", "RUNNING")
        try:
            with (d / "console.log").open("w") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(base / "online.py"),
                        depth,
                        arm,
                    ]
                    + (["--smoke"] if mode == "smoke" else []),
                    cwd=d,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    env=dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(
                            gpu + int(os.getenv("DEVICE_OFFSET", "0"))
                        ),
                        OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="1",
                    ),
                )
            meta = json.loads((d / "meta.json").read_bytes())
            assert (
                meta["seed"] == 42
                and meta["arm"] == arm
                and meta["config"]["search_panel"]["arm"] == arm
            )
            es = rows(d / "epochs.jsonl")
            ps = rows(d / "periods.jsonl")
            ft = [x for x in es if x["stage"] == "ft"]
            assert len(ps) == (2 if mode == "smoke" else 100)
            if mode == "full":
                assert sum(x["quota"] for x in ps) == assignments[job]
            assert all(r["verified"] for r in ps)
            assert len(ft) == (
                1 if mode == "smoke" else (300 if depth == "56" else 240)
            )
            assert (
                ft[0]["lr"] == (0.03 if depth == "56" else 0.05)
                and (d / "final.json").exists()
            )
            if mode == "full":
                assert all(
                    x["n"] == 50000 and x["steps"] == (391 if depth == "56" else 782)
                    for x in ft
                )
            write(d / "status", "PASSED")
        except Exception:
            write(d / "status", "FAILED")
            raise


if __name__ == "__main__":
    assert __debug__
    assert not Path("status").exists()
    write("assignments.json", json.dumps(assignments))
    stop = threading.Event()

    def monitor():
        while not stop.wait(60):
            try:
                summary()
            except (OSError, ValueError):
                continue

    write("status", "RUNNING")
    t = threading.Thread(target=monitor)
    t.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:

            def worker(gpu):
                for job in queues[gpu]:
                    run(gpu, job)

            list(pool.map(worker, range(4)))
        write("status", "PASSED")
    except BaseException:
        write("status", "FAILED")
        raise
    finally:
        stop.set()
        t.join()
        summary()
