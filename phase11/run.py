"""Four GPU queue, guarded by structural validation and smoke tests."""

import concurrent.futures
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

base = Path(__file__).resolve().parent
arms = ["G21", "C", "G66", "S", "G6", "A", "B"]
tasks = [(net, a) for net in [110, 56] for a in arms]


def write(p, s):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(s)
    tmp.replace(p)


def rows(p):
    return (
        [
            json.loads(x)
            for x in p.read_bytes().splitlines(keepends=True)
            if x.endswith(b"\n")
        ]
        if p.exists()
        else []
    )


def monitor(stop):
    while True:
        try:
            md = [
                "# Seed 42 · " + Path("status").read_text(),
                "",
                "|模型|组|GPU|状态|剪枝期|权重变化|相对 C 换组|决策秒|微调轮|剪后|最佳|末轮|",
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            for n, a in tasks:
                d = Path("full") / str(n) / a

                def get(k, d=d):
                    return (d / k).read_text() if (d / k).exists() else "—"

                ps = rows(d / "periods.jsonl")
                es = rows(d / "epochs.jsonl")
                ft = [v["test"]["top1"] for v in es if v["stage"] == "ft"]
                pr = (
                    json.loads(get("pruned.json"))["pruned"]["top1"]
                    if (d / "pruned.json").exists()
                    else "—"
                )
                switch = sum(
                    x["alpha"] != y["alpha"] for x, y in itertools.pairwise(ps)
                )
                changed = sum(
                    x["chosen"] != x["sets"][x["references"]["C"]]["ids"] for x in ps
                )
                seconds = sum(x["decision_s"] for x in ps)
                md.append(
                    f"|{n}|{a}|{get('gpu')}|{get('status') if d.exists() else '排队'}|{len(ps)}|{switch}|{changed}|{seconds:.2f}|{len(ft)}|{pr}|{max(ft, default='—')}|{ft[-1] if get('status') == 'PASSED' else '—'}|"
                )
            write("report.md", "\n".join(md) + "\n")
            with open("monitor.jsonl", "a") as f:
                print(
                    json.dumps({"time": time.time(), "gpu": gpu, "rows": md[4:]}),
                    file=f,
                )
        except Exception:
            traceback.print_exc()
        if stop.is_set():
            break
        stop.wait(30)


def stage(smoke):
    q = queue.Queue()
    for job in [(56, "G66"), (110, "G21"), (56, "C"), (110, "C")] if smoke else tasks:
        q.put(job)

    def worker(gpu):
        while True:
            try:
                n, a = q.get_nowait()
            except queue.Empty:
                return
            d = Path("smoke" if smoke else "full") / str(n) / a
            d.mkdir(parents=True)
            write(d / "gpu", str(gpu))
            write(d / "status", "RUNNING")
            try:
                with open(d / "console.log", "w") as f:
                    subprocess.run(
                        [sys.executable, "-u", str(base / "train.py"), str(n), a]
                        + (["smoke"] if smoke else []),
                        cwd=d,
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(gpu),
                            OPENBLAS_NUM_THREADS="1",
                            OMP_NUM_THREADS="2",
                        ),
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                ps = rows(d / "periods.jsonl")
                es = rows(d / "epochs.jsonl")
                assert len(ps) == (2 if smoke else 100) and all(
                    x["verified"] for x in ps
                )
                assert len(es) == (4 if smoke else (205 if n == 56 else 345))
                assert (d / "final.json").exists()
                write(d / "status", "PASSED")
            except Exception:
                write(d / "status", "FAILED")
                raise

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))


if __name__ == "__main__":
    assert __debug__
    write("status", "GATE")
    stop = threading.Event()
    t = threading.Thread(target=monitor, args=(stop,))
    t.start()
    try:
        subprocess.run([sys.executable, str(base / "network.py")], check=True)
        write("status", "SMOKE")
        stage(True)
        write("status", "TRAINING")
        stage(False)
        write("status", "PASSED")
    except BaseException:
        write("status", "FAILED")
        raise
    finally:
        stop.set()
        t.join()
