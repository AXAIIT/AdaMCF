"""Check the server monitor until terminal, then mirror and verify state count."""

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

root = sys.argv[1]
args = [
    "ssh",
    "-b",
    "192.168.33.51",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
    "192.168.209.203",
]
errors = 0
while True:
    try:
        state, line = (
            subprocess.check_output(
                args + [f"cd {root} && cat status && echo && tail -1 monitor.jsonl"],
                timeout=35,
            )
            .decode()
            .strip()
            .splitlines()
        )
        data = json.loads(line)
        Path("progress.json").write_text(line)
        if state in ("PASSED", "FAILED"):
            with open("raw.tgz", "wb") as f:
                subprocess.run(
                    args + [f"cd {root} && tar czf - ."],
                    stdout=f,
                    check=True,
                    timeout=300,
                )
            with tarfile.open("raw.tgz") as a:
                a.extractall("raw", filter="data")
            Path("source.txt").write_text(root)
            print(state, data)
            break
        errors = 0
    except (ValueError, subprocess.SubprocessError, OSError):
        errors += 1
        if errors >= 10:
            raise
    time.sleep(45)
