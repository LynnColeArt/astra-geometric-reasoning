#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 diagnostic.py > c1.jsonl
"$HOME/projects/yue2/.venv/bin/python" -u phase.py c1.jsonl full c1-out.jsonl > c1.log 2>&1
python3 diagnostic.py c1-out.jsonl > diagnostic.txt
