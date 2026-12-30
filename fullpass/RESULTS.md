# Four-head adapters active throughout proof generation

**The gain came from supervising the proof.** Activating and training the four heads throughout the sequence with only verdict loss gave 65.10% correct answers and 50.94% correct proofs with correct answers. Adding proof-token loss raised joint success to 56.25%, compared with 51.56% for the earlier answer-only adapter. The answer-only adapter retained the highest observed verdict score, though its difference from the proof-supervised adapter was small and uncertain.

![Paired comparison of proof and verdict reliability](comparison.png)

## Matched results on the four withheld constructions

Each row covers 3,072 trials from three frozen BTR checkpoints, 64 graphs, four phrasings and four subject/sign combinations. The same prompts were used in the previous experiment. The new 4,096-parameter adapters update query, key, value and output projections of heads 5, 7, 9 and 10 in block 8.

| Training and deployment | Correct given proof | Free verdict | Exact proof | Both correct | All four verdicts |
|---|---:|---:|---:|---:|---:|
| Frozen transformer | 51.92% | 51.56% | 70.02% | 37.21% | 0.91% |
| Answer only, answer only | 67.38% | 66.11% | 70.02% | 51.56% | 24.74% |
| Answer only, deployed globally | 67.19% | 64.58% | 70.96% | 51.60% | 22.79% |
| Full pass, deployed at answer only | 66.50% | 65.20% | 70.02% | 50.68% | 22.01% |
| Full pass, deployed globally | 66.93% | 65.10% | 70.74% | 50.94% | 22.53% |
| Full pass with proof loss, deployed at answer only | 66.47% | 65.01% | 70.02% | 50.36% | 19.66% |
| Full pass with proof loss, deployed globally | 67.02% | 65.85% | 80.57% | 56.25% | 22.01% |

Training globally with verdict loss alone gained 0.52 percentage points over activating the old weights globally (paired 95% interval −0.46 to +1.53). This gives little evidence that the earlier decline was caused solely by the deployment mismatch. Relative to the original answer-only system, global verdict-loss training lost 1.01 points of answer accuracy (−1.82 to −0.20) and gained 0.72 points of exact-proof accuracy (−0.88 to +2.25).

## The effect of proof supervision

Relative to the answer-only baseline, training and deploying globally with proof supervision improved exact proofs by **10.55 points** (+7.52 to +13.80) and joint success by **4.69 points** (+2.86 to +6.61). Verdict accuracy changed by −0.26 points (−1.14 to +0.62). Compared directly with global verdict-only training, the proof objective increased joint success by 5.31 points (+3.65 to +7.03).

Proof supervision repaired 363 of the earlier traces and broke 39. Among those 363 repairs, 70 verdicts changed from wrong to correct and 50 went the other way. The final number of correct verdicts across all trials fell by eight, while 144 more trials had both correct. Joint success increased across all seeds, from 52.54% to 54.49% for 1701, 50.68% to 58.69% for 6019 and 51.46% to 55.57% for 23887.

| Construction | Exact proof, answer only → proof loss | Verdict, answer only → proof loss | Both correct, answer only → proof loss |
|---|---:|---:|---:|
| Conditional | 61.98 → 74.35% | 51.56 → 52.08% | 32.81 → 39.19% |
| Relative clause | 70.96 → 80.60% | 72.27 → 71.61% | 58.33 → 61.85% |
| Property first | 50.39 → 70.96% | 48.96 → 49.09% | 24.74 → 34.77% |
| Without exception | 96.74 → 96.35% | 91.67 → 90.62% | 90.36 → 89.19% |

For property-first rules the model generated many more correct deductions but remained at chance on verdicts, even with supplied proofs (49.09%). Conditionals were also weak with supplied proofs (52.47%). The familiar controls retained 93.16% joint success versus 93.10% originally. This supports using the proof-supervised adapter when correct reasoning traces matter. The evidence does not establish improved interpretation of new terminal grammar.

## Verification and limits

The six training runs used causal teacher forcing and selected epochs using familiar validation verdict loss. Free generation used the folded weights at every token without a supplied proof or external rule interpreter. All three base model fingerprints matched the answer-only study before and after training and evaluation. On supplied proofs the folded and separate full-pass computations agreed on every binary decision, with maximum absolute logit difference below 0.00046. The answer-only and native reference replays reproduced the archived verdicts and proof text. The standalone inference function reproduced 24 sampled outputs.

These four templates were held out of fitting and validation but have been examined in prior experiments. The paired intervals resample graphs, conditional on these templates and seeds. See [methods](METHODS.md) for the design, file names and replication steps.
