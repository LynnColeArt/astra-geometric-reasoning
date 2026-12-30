# How the property-first reversal reaches Answer

The strongest individual routes were the values that heads 0 and 8 of blocks 6 and 7 read from the final proof period. This marker is the same token in both prompts. Its contextual representation changes when the polarity word in the queried rule changes.

## Individual effects

Mean change in final True minus False logits, oriented from “forbidden” to “required.” The donor and recipient share the verified proof and distractor sign. Indices start at zero.

| Block | Head | Final period V | Final period output | Final category V |
|---|---:|---:|---:|---:|
| 6 | 0 | −0.01785 | −0.0190 | −0.01375 |
| 6 | 8 | −0.01363 | −0.0137 | −0.00046 |
| 7 | 0 | −0.03034 | −0.0320 | −0.00007 |
| 7 | 8 | −0.01683 | −0.0192 | −0.00478 |

All four final-period value effects were negative in all three checkpoints. Their simultaneous graph-bootstrap intervals exclude zero. Across 14 disjoint roles × 24 heads × 3 operations, the ten individual cells clearing the simultaneous band are the four period swaps and the block 6 head 0 final-category swap, each for V and output. No individual key cell cleared it. The band half-width was 0.00932 over the wider family of 1,404 tests including aggregate interventions. A small effect here does not exclude a role in upstream encoding.

## Joint follow-up

After inspecting the individual effects, we tested heads 0 and 8 in both blocks together. Each row is an actual intervention. Intervals below are pointwise 95% graph-bootstrap intervals, conditional on these checkpoints.

| Selected-head value swap | Shift | Interval |
|---|---:|---:|
| Queried polarity word | ≈0 | within numerical tolerance |
| Earlier periods | −0.0037 | [−0.0044, −0.0031] |
| Final category | −0.0190 | [−0.0224, −0.0157] |
| Final period | −0.0786 | [−0.0878, −0.0698] |
| Final category and period | −0.0976 | [−0.1087, −0.0867] |
| Entire prefix | −0.1014 | [−0.1127, −0.0902] |

At the final category and period, swapping only keys gave +0.0003 [−0.0018, +0.0022]. Swapping both keys and values gave −0.0972. The V-only shift was negative in all three seeds (−0.1399, −0.0695, −0.0833). Its magnitude was about 84% of the −0.1161 shift from exchanging the complete prefix K and V for all heads in both blocks, or 71% of the full input edit (−0.1379). These are ratios of pooled effects. Swaps can interact and the ratios do not partition the computation.

The combined final-category and period V patch changed eight binary decisions in 1,460 directed trials. The experiment locates a route for the small reversed response. It does not explain the broader preference for False or establish that these heads created the wrong sign. Earlier blocks may have written it into the proof states. A next test could trace the final-period residual upstream and swap its incoming attention by rule and sign token before block 6.
