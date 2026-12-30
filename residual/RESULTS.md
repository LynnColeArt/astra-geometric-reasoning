# Where property-first evidence reaches Answer

The strongest consistent backward response entered Answer through attention at zero-based blocks 6 and 7. Swapping just those two blocks’ prefix keys and values reproduced −0.116 logits of the −0.138 mean effect of replacing “forbidden” with “required.” This is about 84% of the pooled shift. It is a ratio of means, not an accuracy or a per-example share.

The full edit changed the binary verdict in only 10 of 1,460 directed swaps (five of 730 distinct comparisons). This study locates a small reversed response. It does not explain the model's large underlying preference for False.

## Joint intervention

| Donor prefix used at | Mean shift | 95% graph interval | 1701 | 6019 | 23887 |
|---|---:|---:|---:|---:|---:|
| All blocks | −0.138 | [−0.160, −0.115] | −0.273 | −0.065 | −0.075 |
| Only 6 and 7 | −0.116 | [−0.130, −0.102] | −0.156 | −0.082 | −0.110 |
| Other ten blocks | −0.022 | [−0.043, +0.002] | −0.117 | +0.017 | +0.036 |

The two-block effect was negative for both fixed distractor signs (−0.125 and −0.107). The complement reinforced it for one checkpoint and opposed it for two. The follow-up used blocks selected from the same sweep. Under bidirectional averaging the complementary effects sum to the full effect by construction, so the complement provides no independent replication.

## Residual and component swaps

Each number is the change in the final True minus False margin after one intervention. All later Answer computations run normally against the recipient prefix. The first column swaps the entire outgoing Answer residual. Attention and MLP swaps replace only the indicated additive update.

| Block | Outgoing residual | Attention | MLP |
|---|---:|---:|---:|
| 5 | +0.011 | +0.013 | +0.003 |
| 6 | −0.046 | −0.075 | −0.018 |
| 7 | −0.105 | −0.056 | −0.021 |
| 8 | −0.135 | −0.026 | −0.041 |
| 9 | −0.146 | −0.016 | −0.021 |
| 10 | −0.143 | −0.004 | −0.054 |
| 11 | −0.138 | −0.024 | +0.015 |

The residual already carried a negative effect into the adapted block 8 in every checkpoint. The block 8 attention effect itself varied from −0.162 to +0.112 across checkpoints. Block 10 produced the largest negative standalone MLP swap. Its output depends on previous states, so a large swap does not identify where the response originated. The component columns cannot be summed.

Attention at blocks 6 and 7 can read any earlier position. These results identify where the effect enters Answer and leave open which heads and source tokens convey it. A targeted next test would interchange individual heads there and separate the queried rule, distractor rule, proof categories and periods.
