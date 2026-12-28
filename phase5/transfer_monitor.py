"""Run in a fresh folder immediately below run02; all candidates fixed in advance."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from frozen_policies import load, models, pools, seeds


def run(script, tag):
    jobs = []
    for i in range(4):
        with open(f"{tag}{i}.log", "x") as f:
            jobs.append(
                subprocess.Popen(
                    [sys.executable, "-u", script, str(i)],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)},
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            )
    while any(j.poll() is None for j in jobs):
        with open("progress.log", "a") as f:
            print(
                tag,
                time.time(),
                sum(
                    len(p.read_text().splitlines())
                    for p in Path(".").glob(tag + "*.jsonl")
                ),
                file=f,
            )
        time.sleep(15)
    assert all(p.returncode == 0 for p in jobs)


def lock():
    existing = set()
    for folder in ("..", "../recheck", "../secondary", "../pooled"):
        for p in Path(folder).glob("compact_*.jsonl"):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                existing.add((r["label"], tuple(r["plan"])))
    rows = []
    for label in models:
        t = load(label)
        for s in seeds:
            for q in [10, 11, 53, 106, 213, 426]:
                if label != "P2" and q > 11:
                    continue
                table = (
                    t[q][s]
                    if q != 10
                    else {
                        v["rule"]: v
                        for v in map(
                            json.loads,
                            Path(f"ten_{label}_{s}.jsonl").read_text().splitlines(),
                        )
                    }
                )
                for k in pools(t[11][s])["expanded"]:
                    plan = table[k]["plan"]
                    if (label, tuple(plan)) not in existing:
                        rows.append({"label": label, "policy": k, "plan": plan})
                        existing.add((label, tuple(plan)))
    Path("locked.json").write_text(json.dumps(rows))
    print(len(rows), flush=True)


if __name__ == "__main__":
    run("transfer_ten.py", "ten")
    lock()
    run("frozen_compact.py", "compact")
    Path("done").write_text("ok")
