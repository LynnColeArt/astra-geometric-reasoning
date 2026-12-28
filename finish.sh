#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=$HOME/projects/yue2/.venv/bin/python
q=$HOME/projects/latentwill/diffusiongemma-lab/.venv/bin/python
export HF_DEACTIVATE_ASYNC_LOAD=1
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -qs '^wall ' fixed.log; do
    if grep -qs '^Traceback' replay2.log hold.log phase.log fixed.log; then exit 1; fi
    sleep 10
done
"$p" score.py archive > archive.txt
"$p" score.py phase.jsonl fixed.jsonl controls.jsonl > preliminary.txt
"$q" -u qwen.py > qwen.log 2>&1
"$p" score.py phase.jsonl fixed.jsonl controls.jsonl qwen.jsonl > scores.txt
