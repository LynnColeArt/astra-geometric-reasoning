# Autonomous decisions at deduction boundaries
 
**The isolated direct gate generated 2,460 exact proofs in 3,072 trials (80.08%).** It reached 66.24% verdict accuracy and 56.41% joint success. Its most common first error was continuing past an already complete proof. Selective key isolation gave no clear aggregate advantage.

We trained the dual-marker architecture on golden-goddess across frozen GPT-2 BTR checkpoints 1701, 6019 and 23887. Each verifier learned separate deduction and terminal embeddings plus a four-head polarity adapter. We also fitted two alternative stopping classifiers for each verifier. One configuration kept shared keys. The other removed traversal's key changes at both boundary types for the verdict query before adding polarity.

Each deployed path uses 6,401 learned parameters beyond the existing traversal model. The frozen vocabulary head proposes a boundary using the period token. The classifier decides which learned embedding takes its place. It sees only prefix activations. The chosen terminal marker and the Answer query are evaluated in a separate verifier computation.

![Autonomous scores and first deviations](dual.png)

All withheld results pool 3,072 trials per condition across 64 graphs, four previously examined constructions, two subjects, two terminal-sign assignments and three checkpoints. The validation set uses familiar wording only. Intervals resample whole graphs and condition on the tested checkpoints and constructions.

## Autonomous generation

Every run begins with the prompt. At each proposed period the gate chooses to continue or emit a terminal marker. The old Answer prediction is blocked. Direct decides from the completed category. Preview processes a provisional deduction marker before choosing. The verifier then consumes the selected prefix. Missing stops count as failures. Both requires the entire category sequence, termination and verdict to be correct.

| Training | Gate | Stops within limit | Correct depth | Exact proof | Verdict | Both | Quartet |
|---|---|---:|---:|---:|---:|---:|---:|
| Shared | Direct | 99.61% | 80.66% | 79.56% | 66.76% | 56.74% | 22.66% |
| Shared | Preview | 99.22% | 76.66% | 76.01% | 66.44% | 55.08% | 23.18% |
| Isolated | Direct | 99.32% | 81.05% | 80.08% | 66.24% | 56.41% | 22.27% |
| Isolated | Preview | 99.32% | 76.37% | 75.55% | 66.21% | 54.33% | 22.53% |

## Termination on verified prefixes

These tests feed a correct proof and ask the classifier for a decision at every category. Complete means that every decision on a proof was correct. The false stop rate is conditional on a nonterminal position.

| Grammar | Gate with isolated keys | Decision accuracy | Terminal recall | False stop rate | Complete |
|---|---|---:|---:|---:|---:|
| Held | Direct | 94.66% | 86.88% | 1.43% | 84.41% |
| Held | Preview | 93.16% | 79.88% | 0.15% | 79.65% |
| Familiar | Direct | 96.36% | 92.97% | 1.94% | 89.39% |
| Familiar | Preview | 99.91% | 99.87% | 0.07% | 99.74% |
| Conditional | Direct | 95.46% | 88.54% | 1.05% | 86.46% |
| Conditional | Preview | 90.36% | 71.48% | 0.13% | 71.22% |
| Relative | Direct | 96.99% | 94.27% | 1.64% | 91.02% |
| Relative | Preview | 93.76% | 81.90% | 0.26% | 81.38% |
| Property first | Direct | 87.00% | 65.10% | 1.97% | 62.63% |
| Property first | Preview | 88.57% | 66.15% | 0.13% | 66.15% |
| Exception | Direct | 99.17% | 99.61% | 1.05% | 97.53% |
| Exception | Preview | 99.96% | 100.00% | 0.07% | 99.87% |

## First error on generated proofs

The table separates failures by the first divergence from the verified proof. A missed stop means the model had already generated every required category correctly.

| Model | Gate | Exact | Traversal error | Premature stop | Missed stop |
|---|---|---:|---:|---:|---:|
| Shared | Direct | 2444 | 148 | 100 | 380 |
| Shared | Preview | 2335 | 148 | 4 | 585 |
| Isolated | Direct | 2460 | 144 | 86 | 382 |
| Isolated | Preview | 2321 | 144 | 6 | 601 |

## Switching key isolation

Each cell gives verdict accuracy. Across each row, model weights, generated tokens, stopping decisions, queries, values and downstream prefix states stay fixed. The columns indicate which marker positions use the original keys before the polarity update. Matched uses the preceding study’s generated tokens and stopping decisions.

| Training | Proof source | Neither | Deduction only | Terminal only | Both |
|---|---|---:|---:|---:|---:|
| Shared | Given | 68.75% | 68.72% | 68.33% | 68.52% |
| Shared | Matched | 67.35% | 67.29% | 66.70% | 66.93% |
| Shared | Direct | 66.76% | 66.80% | 66.24% | 66.50% |
| Shared | Preview | 66.44% | 66.37% | 65.92% | 66.15% |
| Isolated | Given | 68.33% | 68.36% | 68.16% | 68.16% |
| Isolated | Matched | 66.73% | 66.80% | 66.76% | 66.80% |
| Isolated | Direct | 66.18% | 66.24% | 66.21% | 66.24% |
| Isolated | Preview | 66.18% | 66.24% | 66.21% | 66.21% |

## Interpretation

The direct gate with isolated keys generated 139 more exact proofs than preview, a gain of 4.52 percentage points (paired 95% graph interval +0.52 to +8.66). Direct gave up 80 extra premature stops but avoided 219 missed stops on otherwise correct prefixes. Its 382 missed stops accounted for 62.4% of its 612 failed proofs. Only 144 first failures involved a wrong traversal token. Exact proof rates for direct with isolation were 79.79%, 79.98% and 80.47% on checkpoints 1701, 6019 and 23887.

The preview gate recognized 99.87% of terminal positions on familiar verified proofs but only 79.88% on withheld constructions. The direct gate recognized 86.88% on withheld proofs, ranging from 65.10% for property-first rules to 99.61% for “Without exception”. A high average boundary accuracy includes many nonterminal steps. It can conceal a substantial rate of missed stops.

Comparing isolated and shared training under direct stopping gave a −0.33 point joint difference (−1.07 to +0.46). Within the isolated direct model, turning on restoration at both marker types moved verdict accuracy by just +0.07 points (−0.36 to +0.46). These results apply to the newly trained markers. Earlier key interference was measured with ordinary punctuation and separately fitted adapters.

The previous terminal-only system using the old stop decision achieved 83.50% exact proofs, 67.77% verdicts and 59.73% joint success. The autonomous isolated direct model trailed it by 3.32 joint points (−5.57 to −0.98). When given the old model’s generated proofs, this dual verifier reached 58.63% joint success. The historical comparison changes several factors, including the stopping rule. The simpler terminal-only system remains the stronger observed choice for combined accuracy. The learned gates expose a separate termination problem.

## Verification

All frozen parameter fingerprints matched. On 52,885 decisions with identical live and verified prefixes, the largest absolute gate logit difference was below 0.00035. A separate full-sequence verifier reproduced the cached decisions for all 2,960 valid margins across 62 sampled prompts per checkpoint, two training variants, two gates and four key masks. Maximum absolute margin difference was below 0.00014. PyTorch warned that GPU capability 12.1 exceeds its listed 12.0 maximum. Training, inference and checks completed.

The archive includes the selected marker, polarity and gate weights, raw decisions, paired intervals, error counts, training curves, prompt-only inference and METHODS.md. Frozen base models remain on golden-goddess.
