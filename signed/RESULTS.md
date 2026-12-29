# Signed evidence from the final proof category to True or False

**Some correct signs are recoverable earlier than the final decision. Replacing the final projection alone gave little benefit.** A late residual edit made the frozen language head follow a supplied sign in all 588 trials. The source of that sign determined whether the verdict was right.

## The comparison

All main results condition on the 588 exact proofs among 768 unfamiliar-language trials with BTR checkpoints. The prior experiment's native subject selection and deterministic traversal were held fixed. The same 225 original errors and 363 original successes enter every comparison. The directions and binary heads were fitted separately per checkpoint on familiar development examples. No unfamiliar examples entered fitting.

| Intervention | Correct | Accuracy | Fixed | Broke |
|---|---:|---:|---:|---:|
| Unedited verdict | 363 | 61.73% | 0 | 0 |
| Pretraining True/False rows | 364 | 61.90% | 1 | 0 |
| Class-mean final projection | 372 | 63.27% | 37 | 28 |
| Ridge final projection | 369 | 62.76% | 24 | 18 |
| Shuffled-label ridge control | 298 | 50.68% | 177 | 242 |
| Earlier residual sign transferred to answer block 9 | 421 | 71.60% | 83 | 25 |
| Parsed sign written at period block 7 | 437 | 74.32% | 74 | 0 |
| Parsed sign written at answer block 9 | 584 | 99.32% | 223 | 2 |
| Opposite parsed sign at answer block 9 | 4 | 0.68% | 2 | 361 |
| Erase answer block 9 sign coordinate | 300 | 51.02% | 165 | 228 |
| Reflect original answer block 9 coordinate | 248 | 42.18% | 189 | 304 |

The ridge head gained 1.02 percentage points over the frozen model (paired 95% interval −1.17 to +3.40). The class-mean head gained 1.53 points (−1.78 to +4.95). A purely final linear readout problem would be more convincing if these replacements consistently recovered the missing signs. Other projections or calibration distributions remain possible.

![Layerwise sign recovery](residual-trace.png)

## What the model already represented

The trace intersects the last category's period and the Answer marker, immediately after each residual block, numbered 0–11. The strongest observed class-mean probe was at period block 8. Its 421 correct predictions included 83 of the 225 errors made by the final model. It also missed 25 that the model answered correctly. Transferring that probe's binary sign into the answer residual after block 9 yielded exactly the same 421 correct verdicts with the original language head. The unedited normalized final state gave 372 correct with its own class-mean projection.

| BTR seed | Exact proofs | Native | Earlier signal transferred | Ridge head | Parsed sign written late |
|---|---:|---:|---:|---:|---:|
| 1701 | 184 | 131 | 144 | 134 | 182 |
| 6019 | 195 | 127 | 136 | 130 | 195 |
| 23887 | 209 | 105 | 141 | 105 | 207 |

**The transfer was selected after inspecting the layer sweep.** Its +9.86 point gain (+5.38 to +14.34) is descriptive. Period block 7 with the class-mean probe gave 420 correct and period block 9 with ridge gave 411. All three transfers read only hidden states from the same trial. They kept the earlier traversal intervention fixed. Decodability does not establish that the unedited model reads that particular direction or that the same information is absent later in another form.

## What the causal edit establishes

The externally supplied sign came from the previous six heads' unedited attention at the final period. We selected the higher-mass terminal clause and applied the grammar's affirmative or negative interpretation. Reference answers were used for scoring only on evaluation rows. The external rule interpreter itself got 584 signs right. Writing that sign into the answer residual after block 9 made the original output follow it on 588/588 trials. Reversing the supplied sign reversed every verdict. The experiment demonstrates control of the final decision. It cannot show that the correct sign was already present on 584 trials.

For a raw residual x, class midpoint c and unit positive-minus-negative mean direction u, let a be half the distance between familiar class centroids. For supplied sign s in {−1,+1}, we set

    x' = x + [s a − (x − c) · u] u

Only this component changes. Erasure sets the centered coordinate to zero and reflection negates its original value. The period edit replays later blocks, updates the corresponding cached period keys and values and recomputes the Answer state. The answer edit replays only blocks 10 and 11 and the original normalization and projection. Identity replays preserved every prediction. Ten additional random orthogonal directions with the same signed displacement scalar produced 347–443 correct (59.01–75.34%). These controls can carry sign information through the displacement. Their spread cautions against attributing modest gains to a unique circuit.

## Scope and verification

All 4,608 original trials across six checkpoints matched archived generated text, verdicts, traversal call counts and proof-exactness flags. Only exact proofs received the residual tests. A correct proof ensures that the period is terminal and the verdict has a meaningful sign target. These conditional rates are not end-to-end accuracy.

| Control split | Exact proofs | Native correct | Ridge head correct | Late parsed sign correct |
|---|---:|---:|---:|---:|
| BTR familiar | 1,531 | 1,531 | 1,531 | 1,531 |
| BTR depth 5–8 | 1,485 | 1,485 | 1,485 | 1,485 |
| TR familiar | 492 | 490 | 490 | 492 |

The frozen BTR checkpoints explicitly emit the root category. TR starts with its successor. Intervals use 10,000 paired template-cluster bootstrap resamples, grouping related variants and seeds. They condition on the checkpoints and available exact proofs and do not adjust for the layer search.

## Measurement and replication

The cached Looking Glass Trace adapter reconstructs attention at both positions. Maximum absolute pre-projection error was below 0.000014. All six weight hashes matched binding/checkpoints.sha on golden-goddess. PyTorch emitted its GB10 compute-capability warning (12.1 versus advertised 12.0). Computation used FP32 with double-precision probe fitting. Each calibration used exact proofs from the first 64 familiar development quartets, yielding 252, 253 and 256 BTR examples or 240, 126 and 131 TR examples. Per-layer ridge uses centered features, a penalty of 0.1 times the mean diagonal of their sample Gram matrix and the class midpoint as decision threshold. The logit lens applies the model's final normalization and frozen output to each residual.

The final projection test retains the post-normalization vector z. A fitted contrast w produces the two output rows −w/2 and +w/2 with biases that center z at its calibration midpoint. The explicit two-logit calculation agreed with the margin test throughout the unfamiliar split. The projection is used only at the decision. No tied input embedding changed. The pretraining control takes those two output rows from the original GPT-2 weights.

From the archive root run `python3 signed_score.py` with NumPy and `python3 signed_plot.py` with Matplotlib. The signed directory contains per-case margins, calibration vectors, replay CSVs, logs, layers.csv, scores.csv and contrasts.csv. NPZ rows follow the corresponding CSV filtered to exact=1. Feature slots 0–11 are the period, 12–23 the Answer marker and slot 24 the normalized final state. No checkpoint or full activation dump is bundled.

For GPU replication, copy the archive's Python sources to a fresh sibling of astra-binding on golden-goddess. Use the same GPT-2 weight link, pinned Looking Glass installation and panels.json from glass/ as the preceding study. Run signed_trace.py then signed_checks.py in the yue2 environment with OMP_NUM_THREADS=5. Copy generated NPZ and CSV files to signed/ before rescoring. The independent checks repeat all 768 language generations and verify agreement with the first pass.
