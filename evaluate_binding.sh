#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
p=$HOME/projects/yue2/.venv/bin/python
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4
sha256sum -c checkpoints.sha
for seed in 1701 6019 23887; do
  for arm in BTR TR; do
    "$p" -u binding_eval.py "$arm" "$seed" > "$arm-$seed/eval.log" 2>&1
  done
done
