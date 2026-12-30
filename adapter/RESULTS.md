# Four-head polarity adaptation on golden-goddess

**A 4,096-parameter adapter raised answer accuracy on four withheld terminal constructions from 51.56% to 66.11%.** The improvement was concentrated in two constructions. Learned changes to the value and output matrices accounted for most of the observed benefit in the placement comparison.

The three frozen GPT-2 BTR checkpoints received rank-one updates to the query, key, value and output matrices restricted to block 8 heads 5, 7, 9 and 10. We evaluated 3,072 withheld trials per arm. Each of 64 new graphs appeared in four withheld constructions, with two subjects and two opposite settings of terminal polarity, across three checkpoints. We used no symbolic sign interpreter at inference.

![Free generation on four withheld constructions](grammar.png)

## What changed when we changed the weights?

| Intervention | Parameters | Supplied proof | Free answer | Free proof and answer |
|---|---:|---:|---:|---:|
| Frozen | 0 | 51.92% | 51.56% | 37.21% |
| Nonlinear head output | 4,096 | 65.53% | 63.93% | 49.19% |
| Query and key | 4,096 | 57.65% | 57.06% | 42.77% |
| Value and output projection | 4,096 | 67.22% | 65.56% | 50.98% |
| All four projections | 4,096 | 67.38% | 66.11% | 51.56% |
| Same updates on four other heads | 4,096 | 65.33% | 63.90% | 49.45% |
| All four projections, double rank | 8,192 | 67.45% | 65.79% | 51.30% |
| Combined weights active at every token | 4,096 | 67.19% | 64.58% | 51.60% |

The combined answer-only adapter fixed 1,102 incorrect answers and broke 655 correct ones. The net gain was 14.55 percentage points (paired 95% graph-bootstrap interval +12.92 to +16.15). Accuracy across seeds 1701, 6019 and 23887 was 65.53%, 64.94% and 67.87%. All four counterfactual answers were right in 24.74% of sets, up from 0.91%.

Compared with query/key alone, the combined arm gained 9.05 points (+7.65 to +10.48). Against value/output alone the difference was just 0.55 points (−0.36 to +1.46). The comparison holds total parameter count fixed, so ranks per matrix differ. Doubling rank across all projections changed accuracy by −0.33 points (−1.01 to +0.36). The targeted heads beat the same-block control by 2.21 points (+1.11 to +3.35). The control's own sizeable improvement limits any claim that the original four are uniquely suited for adaptation.

**Folding the update into the projection matrices preserved the binary verdicts** when applied at the same decision position. The largest observed absolute logit discrepancy was below 0.00041. Turning on the same weights throughout the sequence instead reduced answer accuracy by 1.53 points (−2.38 to −0.68), while exact proof accuracy increased from 70.02% to 70.96%. Joint accuracy barely changed. This was a deployment test of an answer-trained adapter. Training a globally active adapter would be a separate experiment.

## What generalized?

| Withheld terminal wording | Frozen free | Combined free | Combined supplied | Both reversed-polarity answers right, free |
|---|---:|---:|---:|---:|
| If something is a C, then it is (not) P | 50.00% | 51.56% | 51.69% | 3.65% |
| Anything that belongs to C is (not) P | 49.35% | 72.27% | 75.78% | 47.40% |
| Being P is required / forbidden for a C | 49.09% | 48.96% | 48.83% | 0.52% |
| Without exception, every / no C is P | 57.81% | 91.67% | 93.23% | 83.85% |

The conditional and property-first failures persisted with the correct proof supplied. The property-first construction also held out its polarity vocabulary, so word choice and word order are confounded. Among the familiar controls, Each improved from 50.52% to 94.14%. Performance on the original All/No construction declined from 98.31% to 96.48%.

These are held-out terminal templates within the synthetic benchmark. The inclusion rules, facts and question form stayed familiar. Pretraining exposure is unknown. Intervals quantify graph sampling variation for the four fixed constructions, without adjustment for multiple comparisons.

## Artifacts

See [methods](METHODS.md) for the evaluation protocol, reproducibility steps and arm names. The directory includes test records, training curves, selected checkpoints, data hashes and paired contrasts. The three files ending in -both.safetensors contain the combined adapters. All 18 adapters require their corresponding frozen BTR checkpoint. Transformer fingerprints matched before and after training and evaluation.
