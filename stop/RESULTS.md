# How much does stopping alone cost?

**A graph-verified stopping rule increased exact proofs from 80.08% to 95.28% and correct proofs with correct verdicts from 56.41% to 64.94%.** It recovered 467 exact proofs and 262 joint successes without changing traversal or polarity. It abstained on 145 trajectories and reduced unconditional verdict accuracy by 1.30 percentage points.

![Stopping rule comparison](termination.png)

## Primary comparison

On golden-goddess we forced the isolated dual-boundary model to continue for 32 tokens, then let each policy choose a prefix of that same stream. The graph oracle parses the prompt using known templates, checks subject binding and every edge, and stops at the first valid endpoint for the queried property. It discards polarity. The frozen model alone scores the verdict. Each row covers 3,072 withheld trials across three checkpoints.

| Stop rule | Coverage | Exact proof | Verdict | Both correct | Verdict among responses |
|---|---:|---:|---:|---:|---:|
| Original learned gate | 99.32% | 80.08% | 66.24% | 56.41% | 66.70% |
| Deterministic graph oracle | 95.28% | 95.28% | 64.94% | 64.94% | 68.16% |
| Trajectory-trained gate | 78.61% | 71.94% | 55.40% | 52.12% | 70.48% |
| Graph with trajectory fallback | 96.61% | 95.28% | 65.49% | 64.94% | 67.79% |

Coverage is the fraction returning an answer. Abstentions fail all unconditional scores. The last column compares different subsets. Graph and hybrid have identical joint success by design because fallback is allowed only after a valid proof becomes impossible.

Across graph-paired resamples, the oracle gained 15.20 percentage points in exact proofs (95% interval +11.75 to +18.78) and 8.53 in joint success (+6.58 to +10.58). Unconditional verdict accuracy changed by −1.30 points (−2.67 to −0.10). The oracle retained all previously exact proofs. It recovered all 382 missed endpoints and 85 of 86 premature stops. When forced to continue, one premature stop led to a traversal error. The remaining 144 unreachable paths already had a traversal error before any stopping mistake.

## Why correct proof and correct verdict diverge

Of the 2,927 reachable, verified proofs, the model answered 1,995 correctly and 932 incorrectly. Thus even perfect stopping on these fixed streams leaves substantial polarity error. Of the 467 recovered proofs, 205 still received a wrong verdict. This oracle is a ceiling on exact proofs for these streams and this length limit. It is not a ceiling on unverified answers.

| Construction | Learned exact proof | Oracle exact proof | Oracle verdict among verified proofs |
|---|---:|---:|---:|
| Conditional | 81.25% | 94.79% | 51.92% |
| Relative clause | 86.07% | 94.92% | 78.46% |
| Property first | 59.38% | 95.31% | 49.86% |
| Without exception | 93.62% | 96.09% | 92.14% |

## Trajectory training and fallback

The primary trajectory gate saw every candidate on the forced stream, including large numbers of negatives after an endpoint. Only 11 of 3,072 familiar training trajectories failed to reach an endpoint. The data therefore emphasized overshoots, with few independent examples of failed traversal. On property-first prompts the new gate responded only 44.53% of the time.

Two exploratory controls followed the primary result. Removing post-endpoint candidates only from training caused a validation mismatch. On 6019, epoch zero minimized full-trajectory validation loss and the resulting gate never stopped. Pooled coverage was 64.16% and exact proof accuracy was 50.26%. The matched control removed post-endpoint candidates from both training and validation. It kept all positions from unsuccessful trajectories.

| Matched control | Coverage | Exact proof | Verdict | Both correct |
|---|---:|---:|---:|---:|
| Trajectory gate | 97.82% | 80.44% | 65.20% | 56.54% |
| Graph with this gate as fallback | 99.48% | 95.28% | 66.86% | 64.94% |

The matched trajectory gate’s joint gain over the original was 0.13 points (−0.36 to +0.75). This gives little evidence of a learned improvement. The matched hybrid returned 129 additional answers beyond the oracle. Of these, 59 were correct and 70 incorrect. None had a valid proof. For proof-backed answers use the strict oracle and report the abstentions. If a response is needed despite an invalid path, flag fallback answers separately. These controls change both label balance and optimization step counts.

## Verification

All frozen model fingerprints matched, and the learned policy reproduced all previous stopping decisions and verdicts. Every oracle endpoint agreed with an independent audit against the verified proof. Each distinct cut was scored once per example, then reused across policies. The largest original learned margin discrepancy was below 0.00017. The GB10 exceeded PyTorch's listed GPU capability maximum. All runs and numerical checks completed.

See METHODS.md in the archive for reproduction. Files with prefix- and trim- designate the matched and training-only controls respectively. Raw trial records, gate weights, training curves, summaries and paired intervals are included. Base models and regenerable feature caches remain on golden-goddess.
