"""Read-only mirror. Blocks until all five runs finish or a failure is detected."""

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from budget56 import ARMS, require

require()
root = sys.argv[2]
out = Path("../live56_results")
out.mkdir(exist_ok=True)
ssh = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
]
if os.getenv("ADAMCF_SSH_BIND"):
    ssh += ["-b", os.environ["ADAMCF_SSH_BIND"]]
ssh += ["192.168.209.203"]


def fetch(done):
    path = out / "download.tmp"
    flags = "--exclude=epoch_*.pt" if done else "--exclude=checkpoints --exclude=scores"
    files = "status summary.json queue.log monitor.jsonl smoke full"
    with path.open("wb") as f:
        subprocess.run(
            ssh + [f"cd {root} && tar czf - {flags} {files}"],
            check=True,
            stdout=f,
            timeout=300,
        )
    with tarfile.open(path) as archive:
        archive.extractall(out, filter="data")
    path.replace(out / "logs.tgz")


def report():
    lines = [
        "# Seed 42 · ResNet-56 严格双预算",
        "",
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "|组|GPU|状态|剪枝期|换组期|微调轮|剪后%|最佳%|最新%|FLOPs 减少%|参数减少%|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in ARMS:
        d = out / "full" / a
        if not d.exists():
            continue

        def records(k, d=d):
            p = d / (k + ".jsonl")
            return (
                [
                    json.loads(x)
                    for x in p.read_bytes().splitlines(keepends=True)
                    if x.endswith(b"\n")
                ]
                if p.exists()
                else []
            )

        def load(k, d=d):
            p = d / (k + ".json")
            return json.loads(p.read_bytes()) if p.exists() else {}

        ft = [x["test"]["top1"] for x in records("epochs") if x["stage"] == "ft"]
        ps = records("periods")
        th = load("thop")
        pre = load("pruned").get("pruned", {}).get("top1", "—")
        values = [
            a,
            (d / "gpu").read_text(),
            (d / "status").read_text(),
            len(ps),
            sum(r["changed_groups"] > 0 for r in ps),
            len(ft),
            pre,
            max(ft, default="—"),
            ft[-1] if ft else "—",
            *[round(th[t + "_cut"], 4) if th else "—" for t in ("flops", "params")],
        ]
        lines.append("|" + "|".join(map(str, values)) + "|")
    (out / "progress.md").write_text("\n".join(lines), encoding="utf8")
    return lines


milestones = set()
while True:
    try:
        status = subprocess.check_output(
            ssh
            + [
                f"cd {root} && cat status && echo && grep -l FAILED smoke/*/status full/*/status 2>/dev/null || true"
            ],
            text=True,
            timeout=30,
        )
        done = status.strip() == "PASSED"
        if "FAILED" in status or "/" in status:
            sys.exit(status)
        fetch(done)
        lines = report()
        for marker, count in [
            ("smoke", 4),
            ("pruned", 4),
            ("first", 4),
            ("last_pruned", 5),
        ]:
            current = sum(
                (
                    out
                    / ("smoke" if marker == "smoke" else "full")
                    / a
                    / ("final.json" if marker in ["smoke", "first"] else "pruned.json")
                ).exists()
                for a in ARMS
            )
            if current >= count and marker not in milestones:
                milestones.add(marker)
                print(marker, "\n".join(lines), flush=True)
        if done:
            for a in ARMS:
                d = out / "full" / a
                assert (d / "status").read_text() == "PASSED"
                for k in ["best", "last", "pruned_initial"]:
                    assert (d / f"checkpoints/{k}.pt").stat().st_size > 0
            print("\n".join(lines))
            break
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as exc:
        with (out / "sync.log").open("a") as stream:
            print(time.ctime(), exc, file=stream)
    time.sleep(120)
