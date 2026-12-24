#!/usr/bin/env bash
set -euo pipefail
export REV="${1:?revision}"
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=/opt/conda/bin/python
seed=${2:-42}
mode=${3:-full}
args=()
if [[ "$mode" == smoke ]]; then args+=(--smoke); fi
echo RUNNING > status
trap 'if [[ $(cat status) == RUNNING ]]; then echo FAILED > status; fi' EXIT
arms=(hard soft uniform random)
pids=()
for i in 0 1 2 3; do
  a=${arms[$i]}
  mkdir "$a"
  (
    cd "$a"
    echo RUNNING > status
    export CUDA_VISIBLE_DEVICES=$i
    if "$py" -u "$PYTHONPATH/phase2/train.py" "$a" --seed "$seed" "${args[@]}" > console.log 2>&1; then
      echo PASSED > status
    else
      echo FAILED > status
      tail -30 console.log
      exit 1
    fi
  ) &
  pids+=("$!")
done
(
  while kill -0 "${pids[@]}" 2>/dev/null; do
    date -u
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader || true
    for a in "${arms[@]}"; do echo "$a $(cat "$a/status")"; tail -1 "$a/epochs.jsonl" 2>/dev/null || true; done
    "$py" "$PYTHONPATH/phase2/analyze.py" || echo 'summary deferred'
    if [[ "$mode" == smoke ]]; then sleep 3; else sleep 60; fi
  done
) > monitor.log 2>&1 &
watcher=$!
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
wait "$watcher"
"$py" "$PYTHONPATH/phase2/analyze.py"
if ((rc)); then exit 1; fi
"$py" - <<'PY'
from pathlib import Path
import numpy as np
import json
arms=[Path(x) for x in ('hard','soft','uniform','random')]
with np.load('hard/ids.npz') as ref:
    for arm in arms:
        with np.load(arm/'ids.npz') as split:
            assert all(np.array_equal(ref[k],split[k]) for k in ref.files)
        meta=json.loads((arm/'meta.json').read_text())
        assert json.loads((arm/'final.json').read_text())['matched']==meta['epochs'][1]
        assert len((arm/'epochs.jsonl').read_text().splitlines())==sum(meta['epochs'])
PY
echo PASSED > status
