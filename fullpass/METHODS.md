# Full-pass training protocol

We started from the same three BTR GPT-2 checkpoints as the answer-only study on golden-goddess. The original All/No training language and proof format were unchanged. Every new adapter uses 4,096 trainable scalars in block 8, restricted to the joint 256-dimensional subspace of heads 5, 7, 9 and 10 (zero-based). Query, key and value each have a rank-one 768→256 update. The output projection has one rank-one 256→768 update. No base weights or language-head rows are optimized.

## Matched conditions

| CSV name | Training | Inference |
|---|---|---|
| native | Frozen baseline | Frozen baseline |
| both | Original answer-only verdict loss | Answer only |
| global | Original answer-only verdict loss | Every position |
| full_local | Full pass, verdict loss | Answer only |
| full | Full pass, verdict loss | Every position |
| proof_local | Full pass, verdict and proof losses | Answer only |
| proof | Full pass, verdict and proof losses | Every position |

The main comparison is full versus both. Full versus global isolates training scope while keeping deployment global. For full versus proof only the training objective changes. The local cross-checks evaluate globally trained matrices solely at the final decision. Global predictions for the old adapter are the archived all-position test of the same matrix updates. The prior native and answer-only predictions were independently replayed and compared to the archive, including proof text, validity, exactness and correctness.

All new updates were active on prompt, category tokens and answer delimiter at training time. We reused the frozen inputs to block 8 for identical token sequences. Each optimizer step recomputed the updated block and all later layers. Training uses causal teacher forcing, so earlier positions cannot attend to later proof tokens or the verdict. Free evaluation generates every proof token greedily from the original prompt with no supplied proof, parser, sign intervention or oracle. This is supervised fine-tuning, without sampling proofs during optimization.

The main loss is binary cross-entropy via the two logits for False and True immediately after the Answer delimiter. The second arm adds mean full-vocabulary cross-entropy on every category token and the Answer delimiter. Both losses have coefficient one. Each candidate was selected solely by minimum familiar development verdict loss, including epoch zero, to match the original criterion. AdamW used learning rate 0.003, weight decay 0.01 and gradient norm clipping at 1. Each arm ran 12 epochs of 16 batches of 64, with the original initialization seed and shuffle order. The three base seeds were 1701, 6019 and 23887.

## Data and interpretation

The archived training, development and test files were reused byte-for-byte. Their SHA-256 digests are in adapter/data.log. There are 1,024 training prompts and 192 familiar validation prompts. Four terminal constructions were excluded from fitting and epoch selection. The test data cross 64 graphs, two subjects, two opposite terminal-sign assignments and six forms. Four forms are held out and two are familiar controls. Each held-out form therefore has 768 trials across the three seeds. These were the same four constructions examined in the earlier experiment, so this is a paired follow-up, not a new blind benchmark. Only terminal wording changes. The property-first construction also uses withheld polarity vocabulary. Original pretraining exposure is unknown.

During global inference the updates are folded into a private block copy at every position, including the autoregressive KV cache. Separate and folded logits are checked on supplied proofs. We compare free generation to a separate test supplying the correct proof. The limit of 32 generated tokens includes the Answer delimiter. A missing delimiter fails the trial. A joint success requires every proof token, the delimiter and the verdict to be correct. Flip pair requires both opposite-sign answers for one subject to be correct. Quartet requires both subjects and both sign settings. The 95% paired percentile intervals use 10,000 graph resamples with seeds, phrasings and counterfactuals kept together. They are conditional on these seeds and grammar templates. Comparisons are exploratory, with no multiplicity adjustment.

## Reproduction

From the archive root run `python3 full_check.py`, `python3 full_score.py` and `python3 full_plot.py` using NumPy and Matplotlib. The fullpass folder contains per-case outputs, training curves, epoch selections, transitions, summary, paired contrasts and six selected adapter files. The adapter folder contains the answer-only controls and original dataset. Frozen model weights remain on golden-goddess.

For a new GPU run, use a fresh sibling of astra-binding with the archive's Python sources. Follow the earlier adapter study's environment setup, including the GPT-2 link, pinned Looking Glass installation and yue2 environment. Copy adapter/adapt-*.jsonl and adapter/BTR-*-both.safetensors there. Run the following sequentially.

```bash
export OMP_NUM_THREADS=5
python full_train.py
python full_eval.py
```

Copy the new curves, per-case fullpass CSVs and selected weights into fullpass/ for scoring. On the original host full_infer.py can also be run in the experiment directory with a quoted puzzle prompt, a matching --seed and --objective full or proof. It loads only an in-memory copy of the merged block. The GB10 device reports compute capability 12.1 and the installed PyTorch build lists support through 12.0. FP32 checks and replay comparisons are used to check numerical consistency.
