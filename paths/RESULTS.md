# How signed evidence reaches the answer

**Four attention heads in block 8 carried nearly the entire measured response to a polarity edit at the final category period.** Later computations amplified it. We found no single component whose removal reliably corrected the model's sign errors across both polarities.

We used Looking Glass on golden-goddess with the three frozen GPT-2 BTR checkpoints. We kept the prior native binding and deterministic traversal settings. The analysis covers all 588 exact unfamiliar-language proofs, plus 1,531 exact familiar primary proofs and 1,485 exact proofs at depths 5–8. Scores are conditional on exact proofs. For each sample we verified all 3,840 generated texts, traversal counts and verdicts against the signed trace study before analyzing the 3,604 exact proofs.

![Sign transmission through block 8](paths.png)

## The timing of the signal

We set one coordinate of the period residual to its familiar positive or negative class centroid. The outcome is the difference between the two runs in the final True-minus-False logit margin. A positive difference means the model moved toward True with the positive edit. A flip counts an actual change in verdict between the runs. These are sensitivity measurements, not accuracy gains.

After period block 8, switching signs changed the mean margin by only +0.010 logits and flipped one verdict in the reverse direction. After period block 7, the mean change was +5.368 and 175 verdicts flipped in the expected direction. The block-8 keys and values are computed from the block-7 output. Editing after block 8 misses that read. Directions were fitted separately at each block, so timing alone cannot explain the difference. Isolating which keys and values change provides the stronger test below.

## Which paths carry the change?

We replayed each sign edit at the period. At the Answer marker, only the specified attention heads received the modified key and value for that period. Other heads retained the original period key and value. Downstream queries, residuals and MLPs recomputed unless explicitly held fixed. Layer and head indices start at zero.

| Answer heads receiving edited period data | Mean logit change | Forward flips | Reverse flips |
|---|---:|---:|---:|
| All eligible heads | 5.368 | 175 | 0 |
| 8.7 alone | 2.969 | 99 | 0 |
| 8.5 alone | 1.075 | 42 | 0 |
| 8.9 alone | 0.651 | 21 | 0 |
| 8.10 alone | 0.607 | 24 | 0 |
| Four together | 5.334 | 170 | 0 |
| All other eligible heads | 0.021 | 1 | 1 |
| 8.3 alone | 0.024 | 1 | 1 |

The four-head edit and unrestricted edit flipped 169 of the same trials. Both moved the margin in the expected direction on all 588. The 95% graph-bootstrap intervals for mean change were 5.05–5.60 for the four heads and 5.08–5.64 for unrestricted propagation. The four-head means were 4.87, 5.29 and 5.78 across seeds 1701, 6019 and 23887. Head 8.7 was the strongest individual path in every seed.

We selected the four largest individual effects on the unfamiliar sample, so the grouped test is exploratory. The same four heads ranked highest on the two familiar control sets. Their grouped effect was 1.35 logits on familiar primary and 1.56 on depth, with zero and two flips respectively. Interactions mean that individual effects do not add. The measured concentration concerns the tested sign direction, not every possible representation of polarity.

## Downstream amplification

For each condition below the four heads received edited period data. We held indicated outputs at their unedited values. The remaining computations ran normally.

| Held at original output | Mean logit change | Forward flips |
|---|---:|---:|
| Nothing | 5.334 | 170 |
| Block 8 MLP alone | 2.794 | 88 |
| MLPs in blocks 8–11 | 1.107 | 35 |
| Attention heads in blocks 9–11 | 3.171 | 103 |
| Both groups | 0.331 | 11 |

The block 8 MLP had the largest individual amplification effect under this test. No tested single downstream clamp reversed the aggregate direction. The four-head residual update had a small direct effect through final normalization and the language head. Most of its impact depended on later computation.

## Did the edit repair the original errors?

The prior period block 8 probe was correct on 421 of 588 proofs. The native verdict failed on 83 of those 421. We used the other 338 as controls and separated positive from negative labels. These groups share the same exact-proof and early-probe criteria. They are not one-to-one matched pairs.

Zeroing answer head 8.3 repaired 54 of the 83 errors, all among the 60 False cases. It repaired none of the 23 True cases. The same edit broke 77 of 173 previously correct True controls and zero of 165 False controls. Across all 588 trials this edit fixed 80 and broke 90. That looks like a shift toward False. It offers little evidence that the head specifically overwrites a correct sign. The best net improvement in the individual removal sweep was eight additional correct answers from removing 10.4, an exploratory maximum across 117 tests.

We also tried using the model's own block-7 probe sign to select the corresponding centroid and passing that change only through the four heads. This requires no reference label or terminal-rule parser beyond the frozen upstream setup. Accuracy rose from 363/588 (61.73%) to 403/588 (68.54%). It repaired 52 errors and introduced 12, including 50 repairs and four regressions in the early-correct subset. The gain was concentrated in negative examples. Choosing the block-8 probe sign in a second pass also gave 403/588, with different individual errors. Neither demonstrates that the unedited model naturally uses the probe's binary threshold.

## Methods and reproduction

The original screen zeroed 12 head outputs before projection and one MLP output separately in each eligible block. The period contributes through its cache at subsequent blocks, so we tested period blocks 7–10 and answer blocks 7–11. The final period block 11 output has no remaining attention block through which to influence the fixed answer token. We used the signed study's familiar-development directions and amplitudes without refitting. The orthogonal control pulse after block 7 changed the mean margin by −0.301 logits, with four forward and 20 reverse flips. The bootstrap resampled graph IDs with variants and seeds together 10,000 times. These intervals condition on the selected heads and checkpoints.

All three passes used the cached Looking Glass trace adapter in signed_trace.py. FP32 identity replays agreed with archived binary decisions, with maximum absolute logit-margin discrepancy below 0.00025. Independently implemented replays of the unrestricted edit and head 8.3 ablation also agreed within tolerance. The installed PyTorch build warned about GB10 capability 12.1 exceeding its listed 12.0 maximum. A memory guard interrupted an overlapping follow-up pass. We reran the entire grouped pass by itself with the guard enabled. The complete rerun supplied the records here.

From the archive root, run the following for CPU analysis with NumPy and Matplotlib.

```bash
python3 path_score.py
python3 path_groups.py
python3 path_plot.py
```

The paths directory contains NPZ margin arrays in the order of the signed CSVs filtered to exact=1. P and A denote the period and Answer positions. M denotes the MLP. The paths files use the post-block-8 sign direction, edges use post-block-7 and follow contains the grouped interventions. See nodes.csv for removals, edges.csv and early.csv for isolated transmission, combined.csv and downstream.csv for output clamps, polarity.csv for sign-stratified counts, transfers.csv for internal sign selection and intervals.csv for grouped uncertainty.

For GPU replication use a fresh sibling directory of astra-binding on golden-goddess with the archive's Python files and the same pinned Looking Glass, GPT-2 and panels.json setup as signed/RESULTS.md. Copy the signed/BTR-*-fit.npz and signed/BTR-*-signed.* files into that directory. Run sequentially in the yue2 environment, then copy generated *-paths.npz, *-edges.npz and *-follow.npz files into paths/ for scoring.

```bash
set -e
export OMP_NUM_THREADS=5
python path_trace.py language primary depth
python path_trace.py --early language primary depth
python path_follow.py language primary depth
```
