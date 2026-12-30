"""Isolated GPU queue. Never launch from the formal repository."""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from budget56 import ARMS, require

require()
base = Path(__file__).resolve().parent


def write(p, s):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(s)
    tmp.replace(p)


def rows(d, k):
    f = d / (k + ".jsonl")
    return (
        [
            json.loads(x)
            for x in f.read_bytes().splitlines(keepends=True)
            if x.endswith(b"\n")
        ]
        if f.exists()
        else []
    )


def monitor():
    while True:
        summary = {}
        for a in ARMS:
            d = Path("full") / a
            if not d.exists():
                d = Path("smoke") / a
            if not (d / "status").exists():
                continue
            p = rows(d, "periods")
            es = rows(d, "epochs")
            ft = [x["test"]["top1"] for x in es if x["stage"] == "ft"]
            entry = {
                "mode": d.parent.name,
                "status": (d / "status").read_text(),
                "gpu": (d / "gpu").read_text(),
                "epochs": len(es),
                "period": len(p),
                "interventions": sum(x["changed_groups"] > 0 for x in p),
                "ft": len(ft),
                "best": max(ft, default=None),
                "latest": ft[-1] if ft else None,
            }
            for k in ("thop", "pruned", "final"):
                if (d / (k + ".json")).exists():
                    item = json.loads((d / (k + ".json")).read_bytes())
                    entry[k] = item["pruned"] if k == "pruned" else item
            summary[a] = entry
        write("summary.json", json.dumps(summary, indent=2))
        with open("monitor.jsonl", "a") as f:
            print(
                json.dumps(
                    {
                        "time": time.time(),
                        "entries": summary,
                        "gpu": subprocess.getoutput(
                            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader"
                        ),
                    }
                ),
                file=f,
            )
        if stop.is_set():
            break
        stop.wait(60)


def worker(gpu):
    while True:
        try:
            a = jobs.get_nowait()
        except queue.Empty:
            return
        for mode in ("smoke", "full"):
            d = Path(mode) / a
            d.mkdir(parents=True)
            write(d / "gpu", str(gpu))
            write(d / "status", "RUNNING")
            try:
                with open(d / "console.log", "w") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            str(base / "train56.py"),
                            "--strict-train56",
                            a,
                        ]
                        + (["--smoke"] if mode == "smoke" else []),
                        cwd=d,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(gpu),
                            OMP_NUM_THREADS="2",
                            OPENBLAS_NUM_THREADS="1",
                        ),
                    )
                p = rows(d, "periods")
                ft = [x for x in rows(d, "epochs") if x["stage"] == "ft"]
                assert len(p) == 100 and all(x["verified"] for x in p)
                th = json.loads((d / "thop.json").read_bytes())
                assert (
                    abs(th["flops_cut"] - 51) <= 0.25
                    and abs(th["params_cut"] - 56) <= 0.25
                )
                assert (d / "final.json").exists()
                if mode == "full":
                    assert len(ft) == 300 and all(
                        x["n"] == 50000 and x["steps"] == 391 for x in ft
                    )
                write(d / "status", "PASSED")
            except BaseException:
                write(d / "status", "FAILED")
                raise


assert not Path("status").exists()
jobs = queue.Queue()
for arm in ARMS:
    jobs.put(arm)
write("status", "RUNNING")
stop = threading.Event()
thread = threading.Thread(target=monitor)
thread.start()
try:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    write("status", "PASSED")
except BaseException:
    write("status", "FAILED")
    raise
finally:
    stop.set()
    thread.join()
    monitor()
