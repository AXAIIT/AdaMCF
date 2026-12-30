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
from run import rows, write

jobs = (
    ["FT" + a for a in "ABCS"]
    if "--controls" in sys.argv
    else ["M", "H", "FT21", "FT66"]
)


five = "--five" in sys.argv
if five:
    jobs = ["A5", "C5", "S5", "D5"]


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
        if len(ft) == 300 and "thop" in data[job]:
            t = data[job]["thop"]
            for label, accuracy, f, p in [
                ("M", 93.40, 53.53, 65.73),
                ("H", 93.27, 66.60, 73.99),
            ]:
                data[job][label] = {
                    "delta_pp": round(max(ft) - accuracy, 3),
                    "exceeds_at_compression": max(ft) > accuracy
                    and round(t["flops_cut"], 2) >= f
                    and round(t["params_cut"], 2) >= p,
                }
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


def run(gpu):
    job = jobs[gpu]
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
                        str(
                            base.parent / "phase13" / "trial.py"
                            if five
                            else base / "paper.py"
                        ),
                        job,
                    ]
                    + (["smoke"] if mode == "smoke" else []),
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
            es = rows(d / "epochs.jsonl")
            ps = rows(d / "periods.jsonl")
            ft = [x for x in es if x["stage"] == "ft"]
            assert len(ps) == (
                0
                if job.startswith("FT")
                else 2
                if mode == "smoke"
                else 100
                if five
                else 150
            )
            assert all(r["verified"] for r in ps)
            assert len(ft) == (1 if mode == "smoke" else 300)
            assert ft[0]["lr"] == 0.03 and (d / "final.json").exists()
            if mode == "full":
                assert all(x["n"] == 50000 and x["steps"] == 391 for x in ft)
            write(d / "status", "PASSED")
        except Exception:
            write(d / "status", "FAILED")
            raise


if __name__ == "__main__":
    assert __debug__
    stop = threading.Event()

    def monitor():
        while not stop.wait(60):
            summary()

    write("status", "RUNNING")
    t = threading.Thread(target=monitor)
    t.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(run, range(2, 4) if "--refit-only" in sys.argv else range(4)))
        write("status", "PASSED")
    except BaseException:
        write("status", "FAILED")
        raise
    finally:
        stop.set()
        t.join()
        summary()
