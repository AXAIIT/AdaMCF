"""Mirror server monitor events, with no interaction with the training processes."""

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

root, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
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

reported = set()
errors = 0
while True:
    try:
        state, raw = (
            subprocess.check_output(
                args + ["cd " + root + " && cat status && echo && cat summary.json"],
                timeout=35,
                stderr=subprocess.PIPE,
            )
            .decode()
            .split("\n", 1)
        )
        data = json.loads(raw)
        (out / "progress.json").write_text(raw, encoding="utf8")
        (out / "source.txt").write_text(root, encoding="utf8")
        if state.strip() in ("PASSED", "FAILED"):
            archive = out / "logs.tar.gz"
            with archive.open("wb") as f:
                subprocess.run(
                    args + ["cd " + root + " && tar czf - --exclude=epoch_*.pt *"],
                    stdout=f,
                    check=True,
                    timeout=1800,
                )
            with tarfile.open(archive) as tar:
                tar.extractall(out, filter="data")
            print(
                state,
                {
                    a: (o["ft"], o["best"], o.get("deviation_pp"))
                    for a, o in data.items()
                },
            )
            break
        for key, v in data.items():
            if v["status"] == "FAILED" and key not in reported:
                print("failed", key)
                reported.add(key)
        for depth in ["110", "56"]:
            group = {k: t for k, t in data.items() if k.startswith(depth + "_")}
            if (
                depth not in reported
                and len(group) == 5
                and all(
                    t["mode"] == "full" and t["status"] == "PASSED"
                    for t in group.values()
                )
            ):
                print("completed", depth, {k: v["best"] for k, v in group.items()})
                reported.add(depth)
            key = "pruned" + depth
            if key not in reported and all(
                group.get(depth + "_" + a, {}).get("periods") == 100 for a in "DEF"
            ):
                print(
                    key,
                    {
                        k: (v["periods"], round(v["decision_s"], 2))
                        for k, v in group.items()
                    },
                )
                reported.add(key)
        errors = 0
    except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError):
        errors += 1
        if errors >= 15:
            raise
    time.sleep(90)
