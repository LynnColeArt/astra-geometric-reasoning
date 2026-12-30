# Termination and polarity on frozen traversal

Replacing polarity alone raised exact-proof-plus-correct-verdict accuracy by 23.67 percentage points. Replacing termination alone gained 8.53 points. Both together gained 38.87 points on the 3,072 withheld trials. The interaction was +6.67 points (95% paired graph bootstrap interval +5.18 to +8.24). This reflects 205 additional verified proofs that the learned evaluator still got wrong after stopping was fixed.

| Stop / polarity | Answer | Exact proof | Both | Coverage | Flip pairs | Quartets |
|---|---:|---:|---:|---:|---:|---:|
| A learned / learned | 66.24% | 80.08% | 56.41% | 99.32% | 33.66% | 22.27% |
| B rule / learned | 64.94% | 95.28% | 64.94% | 95.28% | 34.77% | 24.09% |
| C learned / rule | 80.37% | 80.08% | 80.08% | 81.35% | 79.36% | 64.32% |
| D rule / rule | 95.28% | 95.28% | 95.28% | 95.28% | 95.12% | 90.49% |

A had 302 correct answers without exact proofs. B removed those and gained 262 correct verified answers, explaining the 40-answer decrease. C found signed rules on 39 inexact paths, nine of which yielded the correct answer. D abstained on 145 paths that failed to reach a verified endpoint within 32 tokens. Its performance measures the ceiling under this verifier, decoding budget and hand-coded knowledge of all grammatical templates.

## Looking Glass on verified proofs

The learned evaluator got 1,995 of 2,927 verified withheld proofs right (68.16%), compared with 1,459 of 1,479 familiar controls (98.65%). Of 932 withheld errors, 707 were false negatives. All traced decisions matched deployment. Maximum absolute margin discrepancy was below 0.0002.

| Sign-balanced probe accuracy at Answer | Successful verdict | Failed verdict |
|---|---:|---:|
| After block 7 | 84.74% | 43.72% |
| After block 8 | 97.32% | 16.09% |
| After block 11 | 97.25% | 12.78% |

After block 8 the sign probe agreed with gold on 1,949 successes and 84 failures. It would lose 46 correct answers while recovering 84, a net 38. The terminal-category probe at that same Answer position scored 46.82% on successes and 48.07% on failures. This suggests the two groups differ more in how they express sign than in how well this probe identifies the category. Conditioning on final correctness favors agreement with later states. These comparisons do not identify a causal circuit.

## When the rules reverse

Both proofs had to verify for the same checkpoint, graph, subject and construction. Correct order means the learned True minus False margin was higher in the true case. Both correct also requires the threshold to separate them.

| Wording | Pairs | Correct order | Same verdict | Both correct |
|---|---:|---:|---:|---:|
| Conditional | 364 | 78.30% | 350 | 14 |
| Relative | 364 | 100% | 156 | 208 |
| Property first | 365 | 23.01% | 363 | 1 |
| Exception | 368 | 100% | 57 | 311 |

Relative and exception pairs preserve ordering in all seeds. A single global threshold need not work across pairs. Property-first ordering is below chance in each seed (4.92%, 40.98%, 23.14%). On these pairs the familiar-trained terminal sign probe already ranks just 16.99% correctly after block 7. Applying the frozen language head at Answer gives 45.75% ordering after block 7 and 20.82% after block 8. This motivates testing sign retrieval before and across the adapted block. A uniform threshold adjustment cannot reverse the order of a pair. Both terminal signs change together, so the comparison alone cannot distinguish reading the distractor from misinterpreting “required” and “forbidden.”

The archived methods describe probe training, controls and paired resampling. Full per-seed and per-construction tables accompany the raw decisions and trace readouts.
