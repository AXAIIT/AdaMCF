#!/usr/bin/env bash
set -euo pipefail
export OTO_ROOT="${OTO_ROOT:-/workspace/OTOv2_v2}"
export REV="${1:?revision required}"
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export RUN_DIR="$OTO_ROOT/experiments/adamcf_phase1/runs/$(date -u +%Y%m%dT%H%M%SZ)_${REV:0:10}"
mkdir "$RUN_DIR"
cd "$RUN_DIR"
echo "$RUN_DIR"
echo RUNNING > status
trap 'rc=$?; if ((rc)); then echo FAILED > status; tail -24 console.log; else echo PASSED > status; cat summary.json; fi; exit "$rc"' EXIT
timeout 600 "${PYTHON_BIN:-/opt/conda/bin/python}" -u "$PYTHONPATH/phase1/check.py" > console.log 2>&1 &
job=$!
(while kill -0 "$job" 2>/dev/null; do date -u; ps -o pid,etime,rss,stat --ppid "$job" || true; sleep 5; done) > monitor.log &
watcher=$!
wait "$job"
wait "$watcher"
test -s summary.json
