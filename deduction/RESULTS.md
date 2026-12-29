# Verified intermediate deduction on golden-goddess

**Keeping deductions visible improved quartet accuracy by 23.87 percentage points. The models still rarely switched proofs when the question named the other subject.** None of the three gated runs met the criterion for hiding a deduction. The next training target should be selecting the correct starting fact.

## Matched training

Both curricula started from the same pinned GPT-2 124M weights. Each seed used identical batch order across arms, 8,000 all-decoy training quartets and 1,000 updates. Training used a BF16 backbone and FP32 language-head matrix multiplications for both category traces and answers, with TF32 disabled. Gate and test inference used full FP32. All six checkpoint hashes and the training histories are included.

Every 250 updates, the model generated the next relevant category without being given a proof. Gated runs needed at least 90% exact accuracy at each eligible depth and 80% complete quartets on the development gate. Fixed runs hid one more step at each transition. At the end, the gated models retained all visible steps and the fixed models used three feedback slots. No signed conclusion appeared in any target proof.

| Seed | Final gate quartets | Gated primary quartets | Fixed primary quartets | Difference |
|---|---:|---:|---:|---:|
| 1701 | 17.08% | 27.7% | 4.6% | +23.1 pp |
| 6019 | 19.58% | 29.7% | 4.3% | +25.4 pp |
| 23887 | 20.42% | 28.0% | 4.9% | +23.1 pp |
| Mean | 19.03% | 28.47% | 4.60% | +23.87 pp |

The paired 95% interval is +20.17 to +27.68 points, resampling 232 templates 10,000 times after averaging the paired differences across seeds. The interval conditions on the observed seeds. The primary test contains 1,000 fresh quartets. Each requires four correct answers across relevant and irrelevant starting-category edits.

| Measure | Gated | Fixed |
|---|---:|---:|
| Primary individual answers | 74.91% | 52.76% |
| Primary both-correct flip pairs | 50.33% | 12.57% |
| Primary both-correct invariant pairs | 51.92% | 42.42% |
| Primary invalid outputs | 0.87% | 0.00% |
| Matched-template quartets | 22.13% | 6.67% |
| Depth 5–8 quartets | 28.60% | 3.60% |
| Unfamiliar language quartets | 1.53% | 3.87% |

The gated models generated an exact proof and correct answer on 72.52% of primary prompts and all four proofs and answers on 26.70% of quartets. Their first category was correct on 74.06% of prompts. Of 3,113 first-step errors across the seeds, 2,720 followed the opposite branch, 285 entered a legal dead end and 108 produced other text.

## What happens when only the name changes?

This post hoc intervention reuses each rule block and both facts, asking separately about each subject. When the subjects start in different categories, their answers must differ. There are 2,000 such pairs per seed.

| Gated result on different-category pairs | Rate |
|---|---:|
| Correct for both subjects | 1.27% (76/6,000) |
| Changed answer, either direction | 1.85% |
| Identical generated trace with both outputs valid | 96.83% |
| Correct when the queried subject appeared first | 24.12% |
| Correct when the queried subject appeared last | 75.65% |

Invalid pairs remain in the denominator. Of the 6,000 pairs, 61 had an invalid response. When both subjects shared a category, 97.53% of pairs were fully correct. The pattern is consistent with reliance on fact position and weak use of the queried name.

**Example from seed 1701, primary-0000, variant 1.** Owen starts at fip, which implies map, which implies opaque. Lily starts at vup, which implies vax, which rules out opaque. The model generated “vax.” and answered False to both questions. See witnesses.json for the original wording and more examples.

## Interpretation

The gate prevented premature proof removal. It never demonstrated a successful transition to latent deduction. This experiment also cannot isolate the effect of FP32 because both arms used it. The gated arm received more proof supervision and could generate visible text during inference. Training loops and gate checks together took about 21.9 minutes, excluding model loading and checkpoint writes.

For a follow-up, place both queried names in each training group while keeping the rule block and facts fixed. Require the first generated item to be the named subject's starting category. Gate on both questions being correct when their answers differ, and counterbalance fact order before attempting proof removal again.
