# Causal signed-evidence routing

On golden-goddess, three frozen BTR checkpoints contributed 1,461 verified pairs on withheld forms and 737 on familiar controls. Each pair yielded four independent sign settings, for 8,792 scored prompts. Looking Glass and the isolated Answer replay reproduced all 4,396 original decisions, with maximum absolute margin error below 0.00014. Attention reconstruction errors were below 0.000019. All three restored weight fingerprints matched.

## The queried property-first sign moves the score backwards

These are changes in True minus False logits for negative to positive edits, averaging over the other sign. The last three columns exchange activations from the queried edit. All indices are zero-based.

| Wording | Queried | Distractor | Terminal residual | Four head outputs | Head 5 |
|---|---:|---:|---:|---:|---:|
| Conditional | +0.751 | +0.227 | +0.212 | +0.681 | +0.645 |
| Relative | +6.467 | +0.022 | +5.724 | +6.387 | +5.385 |
| Property first | −0.138 | −0.035 | −0.011 | +0.014 | +0.022 |
| Exception | +10.770 | −0.273 | +5.269 | +4.588 | +4.616 |
| Canonical | +16.233 | −0.878 | +6.875 | +5.713 | +6.576 |
| Each | +15.781 | +0.000 | +14.122 | +14.528 | +12.286 |

Replacing “forbidden” with “required” in the queried rule reduced the property-first margin by 0.138 on average (95% paired graph interval −0.160 to −0.115). All three seeds showed negative means (−0.273, −0.065, −0.075). The effect was negative with the distractor held negative (−0.162) and positive (−0.113). Changing only the distractor had a smaller negative effect (−0.035, interval −0.049 to −0.021). A simple account in which the model reads the distractor with the correct sign cannot explain the result.

The property-first margin averaged between −4.02 and −3.85 in all four settings. Only 0.68% of queried sign edits flipped the decision. The dominant behavioral pattern is an almost unchanged, usually False verdict with a small reversed response. This gives little evidence for reliable inversion of the rule's meaning.

## What the interventions localized

For relative clauses, the head 5 output swap moved the verdict by +5.385 (interval +4.874 to +5.893), compared with +0.030 from four control heads. For exception wording the corresponding shifts were +4.616 (+4.390 to +4.841) and +0.376. Head 5 is a strong causal route in these settings. Head 10 opposed the queried effect on exception cases (−0.819). Output swaps include the base and adapted contribution of each head.

The terminal key and value patches across heads 5, 7, 9 and 10 also differed by wording. Relative clauses gave +4.355 for keys and +1.335 for values. Exception wording gave +1.863 and +3.273. The interventions overlap and can interact. They do not partition the total effect.

For property-first wording, neither terminal residual exchange (−0.011, interval −0.028 to +0.006) nor all four output exchanges together (+0.014, interval −0.007 to +0.038) reproduced the average backwards shift. Individual shifts can cancel. These tests leave the source unresolved. A useful follow-up would exchange the Answer residual entering block 8, then the remaining heads and later MLP outputs separately, using these same fixed-length property-first pairs.

## Scope

The original assignment pairs were selected for verified generation. Same-sign counterfactuals used those fixed proofs and fall outside the original sign distribution. Conditional, relative and each edits also change sequence length. See METHODS.md for patch masks, controls and graph resampling. The effects, seeds and cells CSV files contain all contrasts, including distractor donors.
