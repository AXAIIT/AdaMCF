"""Read-only live mirror. No launch or retry of training jobs."""

import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
cmd = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=10",
]
if os.getenv("ADAMCF_SSH_BIND"):
    cmd += ["-b", os.environ["ADAMCF_SSH_BIND"]]
cmd += ["192.168.209.203"]
for index, root in enumerate(sys.argv[2:]):
    while True:
        try:
            state = subprocess.check_output(
                cmd + [f"cd {root} && cat status"], text=True, timeout=30
            ).strip()
            if state == "FAILED":
                sys.exit(f"inspect {root}")
            done = state == "PASSED"
            flags = (
                "--exclude=epoch_*.pt"
                if done
                else "--exclude=checkpoints --exclude=scores"
            )
            tmp = out / "transfer.tmp"
            with tmp.open("wb") as f:
                subprocess.run(
                    cmd
                    + [
                        f"cd {root} && tar czf - {flags} full smoke monitor.jsonl summary.json sweep.log"
                    ],
                    stdout=f,
                    timeout=300,
                    check=True,
                )
            sub = out / ("refit" if index == 0 else "five")
            with tarfile.open(tmp) as bundle:
                bundle.extractall(sub, filter="data")
            tmp.replace(sub / "logs.tgz")
            if done:
                for d in (sub / "full").iterdir():
                    assert (d / "status").read_text().strip() == "PASSED"
                    assert (d / "checkpoints/best.pt").stat().st_size > 0
                print(sub, state, flush=True)
                break
        except (OSError, subprocess.SubprocessError, tarfile.TarError) as exc:
            with (out / "sync.log").open("a") as f:
                print(time.ctime(), exc, file=f)
        time.sleep(120)
