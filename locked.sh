#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=5
p=$HOME/projects/yue2/.venv/bin/python
echo "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  gpt2.safetensors" | sha256sum -c -
grep -qx PASS validate.log
python3 - <<'PY'
import hashlib,json,pathlib
for split,entry in json.load(open('manifest.json')).items():
    assert hashlib.sha256(pathlib.Path(split+'.jsonl').read_bytes()).hexdigest()==entry['sha256']
PY
for seed in 1701 6019 23887; do
  for arm in A D E F; do
    d=$arm-$seed
    if [[ ! -s $d/final.safetensors ]]; then
      "$p" -u train.py "$arm" "$seed" > "$d.log" 2>&1
    fi
  done
done
