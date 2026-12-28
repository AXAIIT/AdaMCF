"""Mirror server-generated results to a local output directory, never launch jobs."""

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

host = "192.168.209.203"
run = sys.argv[1]
out = Path(sys.argv[2]).resolve() / run
out.mkdir(exist_ok=True, parents=True)
root = "/workspace/OTOv2_v2/experiments/adamcf_phase6/runs/" + run


def fetch(name):
    tmp = out / (Path(name).name + ".part")
    subprocess.run(
        [
            "scp",
            "-q",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=12",
            f"{host}:{root}/{name}",
            str(tmp),
        ],
        check=True,
        timeout=300,
    )
    tmp.replace(out / Path(name).name)


if __name__ == "__main__":
    while True:
        try:
            fetch("status")
            fetch("full_report/report.md")
            fetch("progress.json")
            state = (out / "status").read_text().strip()
            print(datetime.now(), state, flush=True)
            if state in {"PASSED", "FAILED"}:
                fetch("results.tgz")
                subprocess.run(["tar", "-xzf", "results.tgz"], cwd=out, check=True)
                (out / "report.md").write_bytes(
                    (out / "full_report/report.md").read_bytes()
                )
                break
        except (subprocess.SubprocessError, OSError) as err:
            print(datetime.now(), err, flush=True)
        time.sleep(60)
