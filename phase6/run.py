"""Stage 6. From an empty run root: REV=<sha> python -u .../phase6/run.py."""

import concurrent.futures
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase3"))
from sweep import REV, monitor, now, read, rows, write

spec = read(ROOT / "phase6/pools.json")
pools = spec["pools"]
seed = 101


def audit(d, arm, smoke, seed=101, rev=REV):
    meta = read(d / "meta.json")
    f = read(d / "final.json")
    trace = rows(d / "diagnostics/zo.jsonl")
    count, total = (3, 304) if smoke else (100, 1064)
    assert (
        meta["seed"] == seed
        and meta["split_seed"] == 42
        and meta["rev"] == rev
        and meta["arm"] == arm
    )
    assert (
        meta["p2"]
        and meta["magnitude"] == "rms_magnitude"
        and meta["pruning_schedule"] == "uniform"
    )
    assert meta["pool"] == pools[arm] and meta["endpoint_split"] == (
        "validation" if smoke else "test"
    )
    assert f["matched"] == count and f["selected"] == total and not f["shortfall"]
    assert len(list((d / "diagnostics/scores").glob("*.npz"))) == count
    assert (d / "checkpoints/finetuned.pt").exists()

    def pick(e):
        return [r for r in trace if r["event"] == e]

    decisions = pick("decision")
    commits = pick("commit")
    starts = pick("start")
    assert (
        len(decisions)
        == len(commits)
        == len(starts)
        == len(pick("period_time"))
        == count
    )
    epochs = rows(d / "epochs.jsonl")
    assert len(epochs) == sum(meta["epochs"])
    assert all(
        np.isfinite(x["validation"]["loss"]) and np.isfinite(x["train_loss"])
        for x in epochs
    )
    unique = set()
    for p, (r, c, a) in enumerate(zip(decisions, commits, starts)):
        assert not a["skip"] and c["period"] == p == r["period"] and c["match"]
        assert c["selected"] == r["held"]["actual"]["selected"]
        assert r["raw"] == len(pools[arm]) and list(r["choices"]) == pools[arm]
        assert r["forwards"] == (4 * r["unique"] if r["unique"] > 1 else 0)
        assert r["alpha"] == epochs[p + meta["epochs"][0]]["alpha"]

        def winner(pool, r=r):
            if r["unique"] == 1:
                return pool[0]
            return min(
                pool, key=lambda k: np.mean(r["sets"][r["choices"][k]]["search"])
            )

        assert winner(pools[arm]) == r["rule"]
        assert sorted(c["selected"]) == r["sets"][r["choices"][r["rule"]]]["ids"]
        assert np.allclose(r["alpha"], spec["bank"][r["rule"]])
        if arm == "F":
            assert winner(pools["E"]) == r["shadow"]
            assert (
                sorted(r["held"]["E"]["selected"])
                == r["sets"][r["choices"][r["shadow"]]]["ids"]
            )
        unique.update(c["selected"])
        assert len(unique) == (2 * (p + 1) * total + count) // (2 * count)
    return {
        "arm": arm,
        "pruned": f["pruned"]["top1"],
        "final": f["finetuned"]["top1"],
        "matched": count,
        "selected": len(unique),
        "changed": sum(r["changed"] for r in decisions),
        "seconds": sum(x["seconds"] for x in epochs),
        "decision_s": sum(r["decision_s"] for r in decisions),
        "forwards": sum(r["forwards"] for r in decisions),
    }


def stage(smoke, jobs_to_run=None):
    stage = "smoke" if smoke else "full"
    q = queue.Queue()
    for pair in jobs_to_run or [(101, a) for a in "FEADBC"]:
        q.put(pair)

    def worker(gpu):
        while True:
            try:
                seed, arm = q.get_nowait()
            except queue.Empty:
                return
            d = Path(stage) / str(seed) / arm
            d.mkdir(parents=True, exist_ok=True)
            if (d / "status").exists():
                assert read_status(d) == "PASSED"
                audit(d, arm, smoke, seed)
                continue
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "phase2/train.py"),
                arm,
                "--seed",
                str(seed),
                "--split-seed",
                "42",
                "--rms",
                "--p2",
            ]
            if smoke:
                cmd += ["--smoke", "--validation-only"]
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                PYTHONPATH=str(ROOT),
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            tick = time.monotonic()
            write(d / "command.json", {"argv": cmd, "gpu": gpu, "started": now()})
            write(d / "status", "RUNNING")
            print(now(), d, "start", gpu, flush=True)
            try:
                with (d / "console.log").open("w") as f:
                    subprocess.run(
                        cmd,
                        env=env,
                        cwd=d,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                result = audit(d, arm, smoke, seed)
                result.update(wall_s=time.monotonic() - tick, ended=now())
                write(d / "audit.json", result)
                write(d / "status", "PASSED")
                print(now(), d, result, flush=True)
            except Exception:
                write(d / "status", "FAILED")
                raise

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(worker, i) for i in range(4)]
        for f in concurrent.futures.as_completed(jobs):
            f.result()
    if jobs_to_run:
        return
    check_pairing(Path(stage) / "101", smoke, "ABCDEF")
    root = Path(stage) / "101"
    write(stage + ".json", [read(root / arm / "audit.json") for arm in "ABCDEF"])


def check_pairing(root, smoke, arms):
    ref = rows(root / "A/epochs.jsonl")[: 1 if smoke else 5]
    for arm in arms:
        d = root / arm
        with np.load(root / "A/ids.npz") as a, np.load(d / "ids.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files)
        for x, y in zip(ref, rows(d / "epochs.jsonl")):
            assert abs(x["train_loss"] - y["train_loss"]) < 1e-5
            assert x["validation"]["top1"] == y["validation"]["top1"]


def read_status(d):
    return (d / "status").read_text().strip()


def main():
    assert REV and __debug__
    write(
        "protocol.json",
        {
            "seed": seed,
            "split": 42,
            "rev": REV,
            "order": "FEADBC",
            "pools": spec,
            "search": "fixed bank per period; first min CE across 4 rotating batches of 125; skip if one set",
            "primary": "last test Top-1 after 100 FT epochs",
            "stage": "P2",
            "epochs": [5, 100, 100],
            "budget": "uniform 1064 / 2128",
            "started": now(),
        },
    )
    stop = threading.Event()
    t = threading.Thread(target=monitor, args=(stop, 30), daemon=True)
    t.start()
    try:
        write("status", "SMOKE")
        stage(True)
        write("status", "TRAINING")
        stage(False)
        write("status", "PASSED")
    except Exception:
        write("status", "FAILED")
        traceback.print_exc()
        raise
    finally:
        stop.set()
        t.join()


if __name__ == "__main__":
    main()
