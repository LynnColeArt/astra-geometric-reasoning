# Matched GPT-2 experiment

The four conditions use the same GPT-2 initialization, the same seeded quartet order within each seed, and 1,000 AdamW updates. The pinned model is openai-community/gpt2 at 607a30d783dfa663caf39e06633721c8d4cfcd7e. The weights stay outside Git. The three seeds are 1701, 6019 and 23887. All 12 runs are locked. There was no seed selection or early stopping.

## Reproduce on golden-goddess

Use an empty run directory next to the frozen run named astra. Keep the old primary.jsonl in that sibling directory. The earlier released benchmark and Qwen checkpoints are unnecessary. Use the host's yue2 Python environment inventoried in evidence/yue2.lock. Copy the sources and shell scripts to the run directory. Use a fresh directory for repeated experiments.

```bash
set -euo pipefail
p=$HOME/projects/yue2/.venv/bin/python
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4
curl -fsSL https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors -o gpt2.safetensors
echo "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  gpt2.safetensors" | sha256sum -c -
"$p" -m unittest
"$p" corpus.py
"$p" -u validate.py 2>&1 | tee validate.log
bash locked.sh
bash evaluate.sh
"$p" compare.py
"$p" clean_check.py
"$p" precision.py
"$p" audit.py
```

Compare generated manifest.json against evidence/manifest.json. To check the primary comparison from the record archive, run audit.py with NumPy in the extracted directory. It reads no model weights. The training jobs ran directly on Linux aarch64 with GB10, PyTorch 2.10.0+cu130, driver 580.196.07 and BF16 autocast. Torch warned about SM 12.1. Full-recompute and KV checks passed on the device. FP32 gradients and activations agreed within 0.0002 relative error, BF16 within 0.08. The validation log contains the actual values. GPU kernels may have small nondeterministic differences.

## Design

* All 8,000 training groups contain the subject edit, distractor edit, both edits and original. Half are decoys with opposing terminal rules. For the clean half, only the unreachable terminal switches to a different property. The clean rule text therefore varies with the relevant edit. Clean examples admit a lexical shortcut. Their role is to provide simpler supervision. All scored transfer quartets fix every rule across all four prompts.
* The new primary split has 1,000 groups across 232 templates. It changes both the shared suffix length and disconnected component length relative to training. The previous primary data, now called legacy, is secondary. All generated graphs remain in a single family. Checkpoint scores cannot be compared directly to earlier Qwen scores on a different primary sample.
* The two groups in each microbatch have the same depth. Four microbatches give 32 prompts per update. AdamW uses a peak learning rate of 0.00003, 50 warmup steps, cosine decay, weight decay 0.01 and gradient clipping at 1. The model does not use dropout. All arms use a tied vocabulary head, a newline following the prompt, a fixed Answer delimiter and one token for the label with its leading space.
* A uses language-head answer CE only. D progressively hides the verified path over five stages of 200 updates with zero to four feedback embeddings. The hidden prefix length is rounded up to the next complete step. A proof step states the next category or final signed predicate. Only retained proof targets and the answer receive language-model supervision. During training D, E and F use teacher forcing for retained proof steps and an additional MLP CE term weighted 0.5. No held-out example receives any proof text. Without arm C the MLP contribution cannot be isolated.
* E adds 0.1 times the sum of the cosine distance to the irrelevant partner and a hinge with margin 0.2 against the flip partner. F sends each partner to the other same-depth group, correcting for branch orientation to preserve partner labels. The loss uses the last feedback slot only when a slot exists. Per-term gradient norms refer to derivatives at that slot before weighting. Floating-point losses reduce in FP32. Output projections in training and the original evaluation use BF16 autocast.
* Binary LM accuracy compares True minus False logits with ties assigned False. MLP results are separate. Intervals use 10,000 paired bootstrap resamples across structural templates after averaging the three paired seed differences. These intervals condition on the seeds. Seed effects appear separately. Costs exclude checkpoint serialization, data loading and initial model construction.
* The clean development control and full FP32 primary rerun were added after observing training behavior and BF16 ties. FP32 changed inference precision only. Reversing the BF16 tie break is also reported. The original score remains the primary result.
* The exploratory ridge probe fits separately within each true label on 4,000 training decoy prompts. It compares the first reached category to the alternative branch's corresponding category on 4,000 primary prompts. Controls shuffle labels of the category probe within answer class or use word counts. The hidden input is the final slot for D/E/F and the answer delimiter for A. Effective rank is exp(entropy of normalized within-label covariance eigenvalues). This measures dispersion, not causal use of a pathway.

## Output map

The matched directory contains per-seed and per-depth scores, paired effects, timing and checkpoint hashes, probe diagnostics, 25-update learning curves, and precision checks. The records archive contains full step histories and all response records. Checkpoints remain on golden-goddess under ~/projects/research-only/astra-matched/ARM-SEED/final.safetensors. The repository also retains documentation for the earlier frozen experiment.
