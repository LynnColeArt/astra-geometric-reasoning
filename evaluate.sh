#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4
p=$HOME/projects/yue2/.venv/bin/python
for seed in 1701 6019 23887; do
  for arm in A D E F; do
    d=$arm-$seed
    if [[ ! -s "$d/probe.json" ]]; then
      "$p" -u evaluate.py "$d" > "$d/eval.log" 2>&1
    fi
  done
done
