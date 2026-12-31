"""Local read-only monitor. Collect immutable completed trials once and verify hashes."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from budget56 import require

require()
out = Path("../multi56_results")
out.mkdir(exist_ok=True)
remote = sys.argv[2]
ssh = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=12",
    "-o",
    "ServerAliveInterval=20",
]
if os.getenv("ADAMCF_SSH_BIND"):
    ssh += ["-b", os.environ["ADAMCF_SSH_BIND"]]
ssh += ["192.168.209.203"]


def run(c, **kw):
    return subprocess.run(ssh + [f"cd {remote} && {c}"], timeout=360, check=True, **kw)


def download(files, tag):
    arc = out / (tag + ".tmp")
    with arc.open("wb") as f:
        run("tar czf - --exclude=epoch_*.pt " + files, stdout=f)
    with tarfile.open(arc) as t:
        t.extractall(out, filter="data")
    arc.unlink()


def collect(key):
    d = out / "full" / key
    sign = d / "verified.sha256"
    if sign.exists():
        return
    download("full/" + key, "sync")
    hashes = run(
        f"sha256sum full/{key}/checkpoints/*.pt full/{key}/*.json* full/{key}/ids.npz",
        capture_output=True,
        text=True,
    ).stdout
    for line in hashes.splitlines():
        h, name = line.split()
        if "/epoch_" in name:
            continue
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != h:
            raise ValueError(name)
    sign.write_text(hashes, encoding="utf8")


def render(data):
    lines = [
        "# ResNet-56 严格双预算 · 新增 20 组",
        "",
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "|种子 / 方法|GPU|状态|剪枝期|换组期|微调轮|最佳%|最新%|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, x in data.items():
        lines.append(
            "|"
            + k
            + "|"
            + "|".join(
                str(x[v])
                for v in ["gpu", "status", "prune", "changed", "ft", "best", "latest"]
            )
            + "|"
        )
    (out / "progress.md").write_text("\n".join(lines), encoding="utf8")
    return lines


stage = 0
while True:
    try:
        status = run("cat status", capture_output=True, text=True).stdout.strip()
        data = json.loads(run("cat summary.json", capture_output=True).stdout)
        lines = render(data)
        passed = [k for k, x in data.items() if x["status"] == "PASSED"]
        for key in passed:
            collect(key)
        if status == "FAILED" or any(x["status"] == "FAILED" for x in data.values()):
            sys.exit(str(data))
        if status == "PASSED":
            assert len(passed) == 20
            download("status tasks.json queue.log monitor.jsonl summary.json", "logs")
            print("verified", len(passed), flush=True)
            break
        if len(passed) // 5 > stage:
            stage = len(passed) // 5
            print(time.ctime(), len(passed), "passed", flush=True)
    except (OSError, subprocess.SubprocessError, tarfile.TarError, ValueError) as exc:
        with (out / "sync.log").open("a") as f:
            print(time.ctime(), exc, file=f)
    time.sleep(180)
