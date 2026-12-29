# Astra • Matched GPT-2 training on golden-goddess

**The proposed geometric penalty did not meet the transfer threshold.** Its estimated effect changed sign with inference precision. None of the four arms reliably handled competing rules. Hold off on operator extraction from these checkpoints.

## Primary test

Each of three training seeds saw the same 8,000 quartets in all arms, in an order specific to that seed. The primary evaluation used 1,000 new quartets across 232 templates absent from training and the previous primary set. A quartet requires both correct responses to the relevant edit at both settings of the irrelevant edit. The primary metric is the fraction of fully correct quartets, averaged across seeds.

| Arm | BF16 singles | BF16 quartets | BF16 ties | FP32 singles | FP32 quartets | Training per seed |
|---|---:|---:|---:|---:|---:|---:|
| A · answer only | 50.10% | 0.07% | 95.91% | 49.93% | 0.17% | 173 s |
| D · staged feedback and MLP | 50.46% | 2.23% | 43.53% | 50.24% | 0.67% | 232 s |
| E · D plus geometry | 50.36% | 1.77% | 32.30% | 50.07% | 1.00% | 233 s |
| F · shuffled geometric partners | 49.65% | 1.23% | 49.83% | 49.96% | 0.63% | 233 s |

### Paired differences in percentage points

| Contrast | 1701 | 6019 | 23887 | Mean | 95% interval |
|---|---:|---:|---:|---:|---:|
| E − D, locked BF16 | −0.2 | −0.2 | −1.0 | −0.47 | [−1.15, +0.21] |
| E − F, locked BF16 | +0.2 | +2.1 | −0.7 | +0.53 | [−0.03, +1.12] |
| E − D, FP32 check | −0.1 | +0.9 | +0.2 | +0.33 | [−0.07, +0.75] |
| E − F, FP32 check | −0.3 | +1.4 | 0.0 | +0.37 | [−0.09, +0.82] |

The intervals resample whole templates 10,000 times after averaging paired group differences across the three seeds. They describe template uncertainty conditional on the seeds. The five-point threshold, improvement in all three seeds, and a positive interval for E versus D all failed. The semantic pairing advantage over F is also uncertain.

BF16 ties went to False. Breaking ties toward True instead put E − D at −0.10 points. After observing the ties, I reran all 48,000 primary predictions in FP32 using the same weights. No ties remained. This check cannot undo any effect of BF16 during training. The different rankings make a winner claim unsafe.

## What the models learned

All twelve checkpoints solved all 200 development quartets when the unreachable rule targeted an unrelated property. Restoring the competing rule left mean single accuracy between 49.38% and 50.29% across arms. This exploratory control is consistent with taking a shortcut when only one property matches. It does not identify an exact algorithm.

D, E and F averaged 100% training answer accuracy in stage 3 of 5, when the retained text still included the signed terminal step. They averaged about 75% once all proof text disappeared. Half the training groups were clean. A clean-perfect and decoy-chance policy predicts precisely that average.

| BF16 quartet accuracy | Matched | Depth 5–8 | Language | Earlier primary | Auxiliary head on new primary |
|---|---:|---:|---:|---:|---:|
| A | 0.13% | 0.00% | 0.20% | 0.13% | n/a |
| D | 0.80% | 2.07% | 0.87% | 1.70% | 0.37% |
| E | 1.73% | 1.60% | 0.53% | 1.40% | 0.73% |
| F | 2.07% | 1.47% | 1.13% | 1.30% | 0.47% |

Within-label effective rank at the last feedback slot averaged 5.25 for D, 3.55 for E and 5.17 for F. The intermediate-category probe averaged 51.3% for E, close to the lexical control at 51.0%. The lower rank suggests concentration, but does not establish two-point collapse or causal use of a proof representation.

## Decision and scope

The geometric penalty added about one second per seed over D. The missing benefit is transfer. Before increasing the training budget, test a full-precision language projection during training and measure whether the model can generate the next verified deduction under competing rules before removing proof text. Use fresh held-out structures for confirmation. These runs only test the specified loss and schedule in this graph family.

The training loops took 43.5 minutes in total. All 12 checkpoints were hashed and retained on golden-goddess. Detailed methods, reproduction commands, training curves, checkpoint hashes and seed-specific results accompany this report.
