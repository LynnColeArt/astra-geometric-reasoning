# Separate traversal and polarity adapters

**A fresh read of the generated proof gave the highest average joint success, 58.27%.** On golden-goddess we trained two independent 4,096-parameter adapters for the same four heads of each frozen GPT-2 BTR checkpoint. Traversal learned to continue the proof after the first category. Polarity learned to answer given a verified proof. At test time traversal generated the entire proof from the prompt. In the text handoff, the base model with polarity alone reread the prompt and generated proof. This costs a second pass.

![Proof and verdict accuracy on withheld constructions](composition.png)

## Matched results

Each system faced 3,072 withheld trials across 64 graphs, four constructions, two subjects, two sign assignments and three checkpoints. Only the first numeric column supplies a reference proof. Both requires an exact generated proof and a correct verdict. Sign pair and quartet require correct verdicts under both sign assignments for one subject and for both subjects respectively.

| System | Verdict given proof | Exact proof | Verdict | Both | Sign pair | Quartet |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 51.92% | 70.02% | 51.56% | 37.21% | 4.56% | 0.91% |
| Traversal | 51.53% | 83.50% | 51.60% | 43.62% | 4.30% | 0.91% |
| Polarity | 67.35% | 70.02% | 66.02% | 51.53% | 33.66% | 24.48% |
| Both in shared heads | 63.18% | 83.50% | 62.27% | 54.07% | 25.26% | 17.58% |
| Both via text handoff | 67.35% | 83.50% | 66.41% | 58.27% | 33.66% | 24.61% |
| Joint rank 2 | 65.95% | 80.50% | 64.65% | 55.05% | 30.40% | 20.18% |
| Earlier joint rank 1 | 67.02% | 80.57% | 65.85% | 56.25% | 32.88% | 22.01% |
| Earlier polarity | 67.38% | 70.02% | 66.11% | 51.56% | 33.85% | 24.74% |

## Text handoff by construction and checkpoint

| Subset | Verdict given proof | Exact proof | Verdict | Both | Sign pair | Quartet |
|---|---:|---:|---:|---:|---:|---:|
| Conditional | 51.69% | 77.73% | 51.69% | 40.49% | 3.39% | 0.52% |
| Relative | 75.65% | 85.68% | 73.44% | 66.41% | 47.66% | 27.08% |
| Property first | 48.83% | 74.09% | 49.09% | 36.20% | 0.00% | 0.00% |
| Exception | 93.23% | 96.48% | 91.41% | 89.97% | 83.59% | 70.83% |
| Familiar | 97.07% | 96.61% | 95.44% | 93.82% | 91.28% | 83.59% |
| BTR-1701 | 66.60% | 82.23% | 65.82% | 56.84% | 32.03% | 24.61% |
| BTR-6019 | 66.60% | 82.42% | 65.62% | 57.13% | 32.42% | 21.48% |
| BTR-23887 | 68.85% | 85.84% | 67.77% | 60.84% | 36.52% | 27.73% |

The familiar row uses 1,536 additional trials. Each checkpoint row pools the four withheld constructions.

## What changed

* **Traversal improved completion.** The frozen model and traversal both chose the correct first category on all 3,072 prompts. Traversal repaired 454 proofs and broke 40, a net gain of 414 exact proofs or 13.48 percentage points (95% paired graph interval +10.16 to +17.06). Verdict accuracy changed by just one net answer.
* **Polarity improved verdicts.** With the same frozen generator it raised verdict accuracy from 51.56% to 66.02%. Feeding it the traversal proofs increased joint success by 6.74 points (+4.88 to +8.66). Verdict accuracy rose only 0.39 points (−0.07 to +0.88).
* **Composition depended on the checkpoint.** Keeping traversal active and applying polarity in the same heads scored 57.32%, 58.30% and 46.58% joint success for 1701, 6019 and 23887. Text handoff changed these by −0.49, −1.17 and +14.26 points. On 23887 even supplied proofs yielded only 54.10% verdict accuracy with shared heads versus 68.85% with polarity alone. Proof errors cannot explain that gap. This test changes both the prefix computation and the active projections at the answer query, so it cannot localize the interference further.
* **The pooled advantage comes from 23887.** Text handoff gained 4.20 joint points over shared heads (+3.45 to +4.92), 3.22 over the parameter-matched joint control (+1.86 to +4.65), and 2.02 over the previous rank-one proof-supervised run (+0.62 to +3.48). The earlier run also supervised the first category. The extra inference pass and different activation schedules limit causal comparisons. Intervals resample graphs, conditional on these checkpoints and templates. They do not measure uncertainty across new model seeds.
* **Grammar remains the bottleneck for polarity.** The handoff system answered 91.41% of “Without exception” prompts correctly. Conditional and property-first verdicts stayed near chance even with reference proofs. No property-first sign pair was answered correctly in both directions. These templates were withheld from fitting and selection but have been examined in previous experiments.

## Checks and files

All three frozen parameter fingerprints matched their earlier values. The retrained polarity weights differed from the archive by at most 0.000237 per element. Three withheld free verdicts changed, all from correct to incorrect. Native proof text and outcomes reproduced the earlier run. Separate and folded polarity projections agreed on every checked decision (maximum absolute logit difference below 0.00036). Prompt-only inference reproduced the recorded proofs and decisions on 24 sampled prompts for each composition. PyTorch warned that GB10 capability 12.1 exceeds its listed 12.0 maximum. The runs and numerical checks completed.

The full study includes METHODS.md, selections.csv, summary.csv, contrasts.csv, transitions.csv, paths.csv, per-trial predictions, training curves, logs and nine adapter files. The base checkpoints remain on golden-goddess.
