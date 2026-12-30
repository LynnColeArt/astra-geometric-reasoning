# Where traversal keys interfere with the verdict

**The largest effect was at the periods separating and ending the generated proof on BTR-23887.** At the Answer query, restoring the frozen keys at those positions before applying polarity increased correct verdicts from 553 to 640 of 1,024. Removing traversal’s key update everywhere raised the count to 655. Thus period positions alone recovered 87 of the 102 net additional correct verdicts (85.3%). The other two checkpoints showed zero net gain from restoring periods.

![Paired verdict changes by semantic role and proof position](key-roles.png)

## Independent interventions

All percentages below measure verdict accuracy on withheld constructions. The pooled column includes 3,072 trials. The 23887 column covers the 1,024 trials on the checkpoint where the prior study found strong key interference. Proof tokens, queries, values, output projections and downstream prefix states remain fixed. Only the selected keys change for the verdict query.

| Keys restored | BTR-23887 | Pooled |
|---|---:|---:|
| None | 54.00% | 62.27% |
| Subject facts | 54.00% | 62.27% |
| Intermediate rules | 54.79% | 62.63% |
| Positive terminal rule | 54.00% | 62.27% |
| Negative terminal rule | 54.30% | 62.40% |
| Both terminal rules | 54.30% | 62.40% |
| Question | 54.20% | 62.30% |
| Newline | 54.00% | 62.27% |
| Whole proof | 62.50% | 65.07% |
| Answer marker | 53.52% | 62.14% |
| Random positions matching proof length | 54.69% | 62.60% |
| Everything except proof | 54.59% | 62.50% |
| All positions | 63.96% | 65.43% |

On BTR-23887, restoring the proof improved verdict accuracy by 8.50 percentage points (95% graph-paired interval +6.74 to +10.25). It beat random positions matched for proof length by 7.81 points (+6.05 to +9.57). Adding proof restoration after already restoring every other position gained 9.38 points (+7.71 to +11.04). Restoring both signed terminal rules alone gained 0.29 points.

## Inside the proof

This second sweep was prompted by the first. It uses the same examples and is exploratory.

| Positions restored on BTR-23887 | Verdict | Change in points |
|---|---:|---:|
| Category tokens only | 54.00% | 0.00 |
| Earlier periods only | 55.57% | +1.56 |
| Final period only | 58.69% | +4.69 |
| All proof periods | 62.50% | +8.50 |
| Whole proof | 62.50% | +8.50 |

Restoring periods fixed 99 verdicts and broke 12. Restoring the entire proof fixed 104 and broke 17. Despite equal accuracy, these two interventions disagreed on 12 verdicts. Restoring category tokens fixed three and broke three. With a supplied verified proof the period effect persisted, from 54.10% to 63.28%. This rules out malformed generated proofs as the sole explanation.

## Scope

| Checkpoint | Shared heads | Proof periods | Whole proof | All keys |
|---|---:|---:|---:|---:|
| 1701 | 66.21% | 66.21% | 66.21% | 66.21% |
| 6019 | 66.60% | 66.60% | 66.50% | 66.11% |
| 23887 | 54.00% | 62.50% | 62.50% | 63.96% |
| Pooled | 62.27% | 65.10% | 65.07% | 65.43% |

Pooled exact proof accuracy remained 83.50%. Joint success rose from 54.07% to 56.84% with proof periods and 57.26% with all keys restored. On 23887 the whole-proof gain came from relative clauses (+37 correct) and “Without exception” (+53), with no net change on conditionals and three fewer correct on property-first rules.

The intervention locates sensitivity to keys at proof boundaries. A period's contextual state may reflect preceding tokens. These tests cannot distinguish punctuation identity from position, the preceding category, or the role of the boundary in the sequence. They also do not establish where polarity is encoded. A matched separator substitution and position control would address that distinction.

## Checks

All 9,216 sequence evaluations per condition, including supplied proofs and familiar controls, matched the earlier decisions at both endpoints. The maximum absolute logit-margin difference was below 0.00015. The detailed sweep reproduced both the shared and proof-only margins exactly. All frozen fingerprints matched. PyTorch warned about the GB10 capability exceeding its listed maximum. Both GPU runs and numerical checks completed.

The archive includes the two sweeps, role tags, changes.csv, checks.csv, summary.csv, contrasts.csv, and the scripts for reproduction. See METHODS.md for mask definitions and statistical limits.
