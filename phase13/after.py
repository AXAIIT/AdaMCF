"""Chain the five-criterion jobs after supervised refits. Never reuse a full directory."""

import os
import sys
import time
from pathlib import Path

parent = Path(sys.argv[1])
assert parent.is_absolute() and (parent / "status").exists()
while (parent / "status").read_text().strip() == "RUNNING":
    time.sleep(30)
assert (parent / "status").read_text().strip() == "PASSED"
assert all(
    (parent / "full" / ("FT" + a) / "status").read_text().strip() == "PASSED"
    for a in "ABCS"
)
script = Path(__file__).resolve().parents[1] / "phase12/launch.py"
os.execv(sys.executable, [sys.executable, "-u", str(script), "--five"])
