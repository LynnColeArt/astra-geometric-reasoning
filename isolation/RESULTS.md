# Attention restoration at the verdict boundary

**On BTR-23887 the traversal update to keys accounted for the largest loss in verdict accuracy.** Keeping polarity active and removing traversal from keys alone fixed a net 102 of 1,024 answers. The same intervention changed the number correct by zero on 1701 and −5 on 6019. The effect is checkpoint-specific.

![Verdict accuracy by intervention](restoration.png)

## Generated proof results

The same 3,072 withheld trials and three frozen checkpoints were used throughout. Every intervention kept the traversal proof fixed at 83.50% exact. Both means an exact proof and correct verdict. Keys and values include the entire prefix visible to the verdict. The first two numerical columns remove only traversal. The last two restore the named projections literally to the frozen transformer, also removing polarity from them.

| Projection restored | Verdict with polarity | Both with polarity | Verdict with frozen projection | Both with frozen projection |
|---|---:|---:|---:|---:|
| None | 62.27% | 54.07% | 62.27% | 54.07% |
| Query | 63.25% | 54.95% | 55.50% | 47.07% |
| Key | 65.43% | 57.26% | 61.13% | 53.09% |
| Value | 62.86% | 54.62% | 57.58% | 49.51% |
| Output | 62.50% | 54.26% | 57.16% | 48.99% |
| All four | 66.44% | 58.27% | 51.82% | 43.85% |

Removing traversal from all four projections gained 4.17 percentage points in verdict accuracy (95% paired graph interval +3.32 to +4.98) and 4.20 in joint success (+3.42 to +4.95). Removing polarity too loses most of the useful verdict signal.

## What happened on BTR-23887

With shared heads this checkpoint answered 54.00% correctly. Isolating keys raised that to 63.96% (+9.96 points, +8.20 to +11.62). Isolating queries, values or output alone gave 57.13%, 55.86% and 54.10%. Averaged over all eight settings of the remaining projections, the key effect was +9.24 points, query +2.75, value +1.87 and output −0.04. Keys also helped when supplying a verified proof, from 54.10% to 64.84%.

Removing traversal from Q, K and V gave 67.58%, all four gave 67.38%, and full text handoff gave 67.77%. These exploratory differences are small. The probe locates interference in the use of traversal-adjusted keys by the verdict query. It does not identify a particular head or token, or establish where grammatical meaning is encoded.

## Is a fresh pass necessary?

Keeping the traversal prefix in blocks 9–11 and switching all four projections to base plus polarity gave 66.44% verdict accuracy and 58.27% joint success. Replaying the entire prompt and proof through the base plus polarity gave 66.41% and 58.27%. The paired joint difference was 0.00 points (−0.29 to +0.29). The systems disagreed on 27 verdicts, with 14 wins and 13 losses for the local switch. The aggregate scores conceal these individual differences.

Under the local switch, verdicts were 51.95% on conditionals, 73.44% on relative clauses, 48.96% on property-first rules and 91.41% on “Without exception”. The switch preserves performance on familiar controls (95.57%) but leaves major gaps on two withheld constructions.

## Verification

All frozen model fingerprints matched. The sweep reproduced every archived traversal, shared-head and handoff decision across free and supplied proofs after retaining exact generated token IDs. The live decoder then matched all 4,608 generated proofs and local-switch verdicts including familiar controls, with a maximum absolute logit-margin error below 0.00026. It caches block 8 inputs and reprojects the keys and values at Answer, avoiding a second transformer pass over the sequence. Speed and memory benefits remain unmeasured. PyTorch warned that the GPU capability exceeded its listed maximum. All runs and numerical checks completed.

The full archive contains METHODS.md, raw predictions, scoring code, summaries, paired intervals, and the 27 differing verdicts in disagreements.csv. All intervals are exploratory and conditional on these three checkpoints and four reused constructions.
