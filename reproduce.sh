#!/usr/bin/env bash
# Copy this repository's scripts to an empty run directory on golden-goddess.
set -euo pipefail
root=$HOME/projects/third-party-tools/Geometric-Reasoner-124M
p=$HOME/projects/yue2/.venv/bin/python
export OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
model=sophontic-geometric-reasoning-124m
run=$PWD
test "$(git -C "$root" rev-parse HEAD)" = df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60
(
  cd "$root"
  python3 demo/evaluation/verify.py
  python3 demo/models/download.py sophontic
  python3 demo/evaluation/make_requests.py --model-id "$model" --output "$run/requests.jsonl"
  "$p" demo/models/pytorch/sophontic_geometric_reasoning.py --device cpu --limit 24 \
    --model-id "$model" --checkpoint demo/models/weights/sophontic*.safetensors \
    --requests "$run/requests.jsonl" --responses "$run/ref"
)
python3 -m unittest
python3 puzzles.py > splits
cat smoke.jsonl dev.jsonl primary.jsonl matched.jsonl depth.jsonl language.jsonl > all.jsonl
python3 controls.py
python3 shortcut.py
for spec in 'archive full replay2' 'archive placeholder hold' 'all.jsonl full phase' 'all.jsonl placeholder fixed'; do
    set -- $spec
    "$p" -u phase.py "$1" "$2" "$3.jsonl" > "$3.log" 2>&1
done
bash finish.sh
"$p" report.py
bash diagnostic.sh
