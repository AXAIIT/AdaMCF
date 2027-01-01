"""S only, run after first batch. Fixed quotas, one refit selected by measured resources."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import launch
from settings import PARAMS
from trial import Trial, paper

extra = os.environ.get("EXTRA_S") == "1"
sizes = [496, 498, 499] if extra else [491, 494, 497, 500]
devices = [0, 2, 3] if extra else [0, 1, 2, 3]
target = 382362 if PARAMS else 124723968
metric = "params" if PARAMS else "flops"
if PARAMS:
    sizes = [550, 553]
    devices = [2, 3]


def read(p):
    return json.loads(p.read_bytes())


class Calibration(Trial):
    def continue_refit(self):
        launch.write("ready", "yes")
        for _ in range(720):
            if Path("decision").exists():
                return Path("decision").read_text() == "refit"
            time.sleep(5)
        raise TimeoutError()


def supervise():
    launch.jobs = list(map(str, sizes))
    processes = {}
    launch.write("status", "RUNNING")
    try:
        for gpu, n in zip(devices, sizes):
            d = Path("full") / str(n)
            d.mkdir(parents=True)
            launch.write(d / "status", "RUNNING")
            with (d / "console.log").open("w") as f:
                processes[d] = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve())],
                    cwd=d,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        CAL_N=str(n),
                        CUDA_VISIBLE_DEVICES=str(gpu),
                        OMP_NUM_THREADS="2",
                        OPENBLAS_NUM_THREADS="1",
                    ),
                )
        winner = None
        while True:
            launch.summary()
            states = [p.poll() for p in processes.values()]
            assert all(s in (0, None) for s in states), states
            if winner is None and all((d / "ready").exists() for d in processes):
                values = {
                    d: read(d / "thop.json")["compact"][metric] for d in processes
                }
                winner = min(
                    values, key=lambda d: (abs(values[d] - target), int(d.name))
                )
                launch.write(
                    "selection.json",
                    json.dumps(
                        {
                            "target": target,
                            metric: {d.name: v for d, v in values.items()},
                            "winner": winner.name,
                        }
                    ),
                )
                for d in processes:
                    launch.write(d / "decision", "refit" if d == winner else "stop")
            if all(s == 0 for s in states):
                break
            time.sleep(60)
        for d in processes:
            r = launch.rows(d / "periods.jsonl")
            assert (
                len(r) == 100
                and sum(i["quota"] for i in r) == int(d.name)
                and all(i["verified"] for i in r)
            )
            ft = [i for i in launch.rows(d / "epochs.jsonl") if i["stage"] == "ft"]
            assert len(ft) == (300 if d == winner else 0)
            assert all(i["n"] == 50000 and i["steps"] == 391 for i in ft)
            launch.write(d / "status", "PASSED" if d == winner else "CALIBRATED")
        assert (winner / "final.json").exists()
        Path("calibration").mkdir()
        for d in processes:
            d.rename(Path("full/S") if d == winner else Path("calibration") / d.name)
        launch.jobs = ["S"]
        launch.write("assignments.json", json.dumps({"S": int(winner.name)}))
        launch.summary()
        launch.write("status", "PASSED")
    except BaseException:
        for p in processes.values():
            if p.poll() is None:
                p.terminate()
        launch.write("status", "FAILED")
        raise


if __name__ == "__main__":
    assert __debug__ and not sys.argv[1:]
    if "CAL_N" in os.environ:
        Path("scores").mkdir()
        Path("checkpoints").mkdir()
        paper.train.main(56, "S", False, Calibration("S", int(os.environ["CAL_N"])))
    else:
        assert not Path("status").exists()
        supervise()
