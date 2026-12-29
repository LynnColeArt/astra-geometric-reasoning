# Verified intermediate deduction · methods and reproduction

See deduction/RESULTS.md for this run. MATCHED.md and FINDINGS.md cover previous experiments and have different data, targets and evaluation rules.

## Question and design

Can GPT-2 124M generate the next category on a verified path under competing rules, and is it useful to wait for that skill before removing visible proof steps? Both curricula use the same pinned GPT-2, seeded auxiliary MLP and seeded order of training groups. All six jobs run on golden-goddess, a GB10 Linux aarch64 host using PyTorch 2.10.0+cu130. The environment inventory is in evidence/yue2.lock. The three seeds are 1701, 6019 and 23887.

Each graph has two opposite terminal rules for the queried property and exactly one signed witness per start. The generator verifies by forward closure and backward reachability, checks the renderer round trip, and independently enumerates all paths to the target. A step names the next category on the unique relevant proof. Some legal outgoing edges lead only to a distractor suffix. They do not count as correct deductions. The target is the sequence of intermediate category names with periods, followed by the Answer delimiter and one binary answer token. There is no signed property statement in the proof. The question subject and irrelevant subject change independently, giving four variants with a fixed rule block.

The fresh data have 8,000 training quartets, 240 gate quartets, 1,000 primary quartets and 500 each on matched, depth and language transfer tests. The primary set holds out shared suffix lengths four and five. Matched reuses training structures with new instances. Depth tests use five to eight edges. Language changes grammar and vocabulary together. These are synthetic instances within a single graph family.

## Training and gate

Each arm runs 1,000 AdamW updates at global batch 32, with four microbatches of eight. Each microbatch contains two same-depth quartets. The peak learning rate is 3e-5 with 50 warmup updates and cosine decay, weight decay 0.01 and gradient clipping at 1. The objective is mean answer CE plus mean retained proof and delimiter CE plus 0.5 auxiliary MLP CE. The geometric penalty is absent in both conditions. The backbone uses BF16 autocast. Both tied vocabulary projections use FP32 hidden inputs and FP32 weights with autocast and TF32 disabled. Loss reductions are FP32. The auxiliary classifier uses the mixed precision training path.

At steps 250, 500, 750 and 1,000, evaluate the next still-visible category greedily from the prompt using full FP32. A category must match all its tokens, including the period, within four tokens. For a transition, require at least 90% correct at every eligible depth and 80% correct across complete eligible quartets. The final check is diagnostic only. The gated arm stays at its current stage on failure. The fixed arm advances every 250 updates. At stage k, feed back k hidden states with positions and differentiable KV reuse, omitting up to k leading categories. Depths without remaining categories are ineligible for the gate. At three slots no training depth has a remaining category.

The gate was specified before scoring. The threshold defines this experiment. It is not calibrated as a universal criterion for reasoning. Failing it leaves more proof supervision and more visible computation at inference. This comparison does not isolate those mechanisms, the effect of an adaptive rule versus always retaining proofs, or the effect of FP32 versus BF16 training.

## Evaluation and audit

Use the final checkpoint in its trained stage. Greedy decoding begins from the prompt alone and stops on Answer, with a cap of 32 generated tokens including the delimiter. Then compare the FP32 True and False token logits. Ties select False. Missing delimiters count as failures. An exact trace requires the entire retained category sequence and a delimiter. An empty target at three slots is not evidence for a correct hidden proof. first_only forces zero slots on fixed checkpoints as a separate diagnostic. No gate or test proof enters generation.

Primary answers are paired by quartet across arms and seeds. Confidence intervals resample the 232 structural templates 10,000 times with replacement after averaging seed differences. They condition on the three seeds. The name-swap follow-up was added after the first gated checkpoint indicated poor performance when start categories differed. It holds every premise fixed, changes the queried name and recomputes the oracle label. Invalid pairs are failures. Scores for both positions use exactly the same bodies. No checkpoint or threshold changed.

The GB10 reported SM 12.1 while the PyTorch build warned of support through SM 12.0. Device tests checked FP32 projections directly against reference operations and checked gradient flow, no future token leakage, target alignment, and greedy versus full-prefix outputs. A single BF16 top-token change at three slots motivated full FP32 gate and test inference. See deduction/validate.log.

## Reproduce

Copy Python and shell files to a new empty run directory on golden-goddess. Link the pinned local gpt2.safetensors from ~/projects/research-only/astra-matched. The launcher verifies its SHA-256. Use the following commands in the run directory.

```bash
set -euo pipefail
p=$HOME/projects/yue2/.venv/bin/python
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4
ln -s "$HOME/projects/research-only/astra-matched/gpt2.safetensors" .
"$p" -m unittest
"$p" deductions.py
"$p" -u verify_deductions.py 2>&1 | tee validate.log
bash run_deductions.sh
sha256sum */final.safetensors > checkpoints.sha
bash assess.sh
"$p" summarize_deductions.py
"$p" -u subject.py
"$p" subject_score.py
```

Compare manifest.json with deduction/manifest.json. GPU arithmetic may vary across runs. To rescore without weights, unpack the records archive and run summarize_deductions.py and subject_score.py from the source bundle with the extracted records as the working directory. Only NumPy and the Python standard library are required to rescore. The six checkpoint files remain on golden-goddess under ~/projects/research-only/astra-deduction/ARM-SEED/final.safetensors.
