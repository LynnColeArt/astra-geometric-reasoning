# Replaying the final head experiment on CUDA

The original study used Linux, PyTorch 2.10.0 with CUDA 13.0, safetensors 0.7.0, tiktoken 0.12.0 and NumPy 2.2.6. See the [training host inventory](evidence/yue2.lock). Use a compatible CUDA build of PyTorch and keep Python assertions enabled. The [CPU analysis](README.md#reproduce-the-final-analysis) works independently.

From the repository root, use the GitHub CLI to retrieve the two Python files needed from the [pinned Relief Looking Glass revision](https://github.com/LynnColeArt/relief/tree/932cd4309a74039ce3c16fa36a53be70420fb599/bench/looking_glass). The adapter verifies the probe digest before import. Set the environment variable to use this installation in place of the original host paths.

```bash
set -euo pipefail
src=$PWD
work=$(mktemp -d)
export ASTRA_LOOKING_GLASS="$work/looking_glass"
mkdir "$ASTRA_LOOKING_GLASS" "$work/run"
rev=932cd4309a74039ce3c16fa36a53be70420fb599
for module in probe stimuli; do
  gh api "repos/LynnColeArt/relief/contents/bench/looking_glass/$module.py?ref=$rev" \
    -H 'Accept: application/vnd.github.raw+json' > "$ASTRA_LOOKING_GLASS/$module.py"
done
echo "Work directory $work"
```

Retrieve the three BTR models and the original GPT-2 initialization. The architecture loads the base before applying the complete trained state.

```bash
while read -r digest path; do
  run=${path%/*}
  [[ $run == BTR-* ]] || continue
  mkdir -p "$work/astra-binding/$run"
  gh release download v1.0.0 --repo LynnColeArt/astra-geometric-reasoning \
    --pattern "$run.safetensors" --output "$work/astra-binding/$path"
  echo "$digest  $work/astra-binding/$path" | sha256sum -c -
done < binding/checkpoints.sha
curl -fsSL https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors -o "$work/run/gpt2.safetensors"
echo "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  $work/run/gpt2.safetensors" | sha256sum -c -
```

Stage the exact inputs, verify hashes and run the two sweeps. The final commands score a separate copy of the data so the archived outputs stay intact.

```bash
cp *.py headroles/inputs.sha "$work/run/"
cp dual/BTR-*-isolated-*.safetensors split/BTR-*-traversal.safetensors \
  adapter/adapt-*.jsonl factorial/BTR-*-factorial.csv \
  routing/BTR-*-routing.csv residual/BTR-*-residual.csv "$work/run/"
cd "$work/run"
sha256sum -c inputs.sha
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
python -m unittest
python -u headroles_run.py >heads.log 2>&1
python -u headroles_joint.py >joint.log 2>&1
mkdir headroles residual
cp *-heads.csv *-joint.csv heads.log joint.log headroles/
cp "$src"/residual/{residual.log,*-pair.csv,*-residual.csv} residual/
python headroles_score.py
python headroles_plot.py
```

The scoring script checks the archived baseline margins at CSV precision. Hardware and kernel differences can trigger this strict check. Inspect discrepancies before combining results.
