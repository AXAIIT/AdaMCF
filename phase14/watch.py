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
announced = False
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
        if "--repeat" in sys.argv:
            for suffix in ("G21", "CF", "SF", "CP", "SP"):
                group = {k: v for k, v in data.items() if k.endswith("_" + suffix)}
                if (
                    suffix not in reported
                    and len(group) == 4
                    and all(
                        v["mode"] == "full" and v["status"] == "PASSED"
                        for v in group.values()
                    )
                ):
                    print({k: (v["best"], v["deviation_pp"]) for k, v in group.items()})
                    reported.add(suffix)
            if not announced and any(v["status"] == "FAILED" for v in data.values()):
                print("failed", [k for k, v in data.items() if v["status"] == "FAILED"])
                announced = True
        elif (
            not announced
            and data
            and (
                all(o["mode"] == "full" and "deviation_pp" in o for o in data.values())
                or any(o["status"] == "FAILED" for o in data.values())
            )
        ):
            print(
                {
                    a: (o["status"], o["ft"], o.get("deviation_pp"))
                    for a, o in data.items()
                }
            )
            announced = True
        errors = 0
    except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError):
        errors += 1
        if errors >= 15:
            raise
    time.sleep(90)
