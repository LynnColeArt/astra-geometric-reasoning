# What the model carries at a proof boundary
 
**The final period carries information the model uses for its verdict.** Transplanting the opposite-sign final state changed 481 answers. The same intervention on the first period changed none. Replacing the final period with another single token also reduced accuracy, even when every earlier separator stayed unchanged.

## Reading out category and polarity

Across 3,072 verified proofs in four withheld constructions, a linear probe trained on familiar wording identified the category just completed at 94.01% of final periods after block 4. At earlier periods it reached 90.12%. The sign of the queried claim became readable later, especially at the final period. Blocks are numbered from zero. The probes use no subsequent tokens.

| Proof depth | Sign accuracy at period 1 | Period 2 | Period 3 | Period 4 |
|---|---:|---:|---:|---:|
| 2 | 52.27% | **67.99%** | | |
| 3 | 50.20% | 51.79% | **70.44%** | |
| 4 | 49.90% | 50.10% | 51.79% | **68.35%** |

These are post-block-7 residuals immediately before the adapted attention. The pooled final-period sign probe reached 68.91%, versus 51.02% on earlier periods and 51.60% for shuffled final-period labels. Familiar test wording reached 99.28% at the final period. The same probe design on the model's own greedy proofs gave 67.68% final and 51.10% earlier on withheld prompts. The category probe at block 4 reached 93.03% final and 89.88% earlier on those generated proofs. It predicts the emitted category, even when that category is wrong for the problem.

| Withheld construction | Final category after block 7 | Final sign after block 7 |
|---|---:|---:|
| Conditional | 84.90% | 51.82% |
| Relative clause | 85.42% | 78.65% |
| Property first | 83.98% | 48.70% |
| Without exception | 81.38% | 96.48% |

All four constructions carried substantial category information. Two had little transferable polarity signal in this readout. Failure of a linear probe does not establish that the underlying information is absent.

![Probe accuracy and sign interventions](boundary.png)

## Causal evidence from matched sign reversals

Both terminal rules reverse sign, but the subject, category sequence and proof token positions remain fixed. For each recipient we transplanted the donor's post-block-7 residual at selected positions and scored the original answer. The baseline has both adapters active at the verdict and a supplied proof. It differs from earlier free-generation and key-restored conditions.

| Position swapped | Verdict accuracy | Decisions changed |
|---|---:|---:|
| None | 63.18% | 0.00% |
| First period | 63.18% | 0.00% |
| Last category token before each period | 63.05% | 0.20% |
| Answer marker | 52.08% | 11.17% |
| Final period | 47.79% | 15.66% |
| Every period | 47.79% | 15.59% |
| All positions | 36.82% | 26.76% |

The final-period transplant reduced accuracy by 15.40 percentage points (paired 95% graph interval 13.74–17.09 points). Patching all periods produced the same decisions as patching the final period alone on 3,070 of 3,072 trials. Separately patching nonfinal positions 1, 2 and 3 changed zero, one and two decisions in their respective eligible sets. On the 816 directed cases where both original sign variants were answered correctly, the final-period patch made 476 (58.33%) follow the donor. Patching the preceding tokens did so on five (0.61%).

| Checkpoint | Original | Final period swapped | Change |
|---|---:|---:|---:|
| 1701 | 67.38% | 42.87% | −24.51 points |
| 6019 | 68.07% | 49.41% | −18.65 points |
| 23887 | 54.10% | 51.07% | −3.03 points |

The weakest effect occurred on 23887, where the earlier study found the largest key interference. The experiments manipulate different quantities. Restoring keys removes a traversal update within a prompt. Swapping residuals transfers a different prompt's information while leaving the shared-head computation active.

The 576 trials with matched subject-switch positions give another control. Swapping all period states from the opposite subject lowered accuracy from 63.37% to 46.53%. When the recipient’s label was preserved by also reversing terminal signs, accuracy was 62.85%. This supports sensitivity to signed evidence, though same-sign swaps still changed individual decisions.

## Changing punctuation without moving tokens

The same verified categories and the Answer marker occupy identical positions in each variant. The period baseline is 63.18%. Each alternative takes exactly one token.

| Replacement | Earlier only | Final only | Every separator | Final sign probe when all changed |
|---|---:|---:|---:|---:|
| Semicolon | 64.10% | 52.64% | 54.17% | 60.35% |
| Comma | 62.50% | 56.90% | 56.80% | 63.05% |
| Vertical bar | 63.25% | 52.18% | 54.62% | 59.57% |

Changing earlier separators left verdict accuracy within one point of baseline. Changing the final separator alone cost 6.28–11.00 points. Some polarity remained readable by the period-trained probe with every separator replaced. The model appears especially sensitive to the final proof format. A learned expectation for the token immediately before Answer is a plausible explanation. This study does not establish a context-independent punctuation mechanism or a discrete internal register.

## Verification

The three frozen fingerprints matched across all runs. All 4,608 verified-proof examples reproduced the prior shared-head, period-key and all-key decisions, including familiar controls. The largest endpoint logit-margin difference was under 0.00015. Full swaps reproduced donor decisions. The raw archive includes per-boundary predictions, intervention margins, graph-paired intervals, checks, logs and reproduction instructions in METHODS.md.
