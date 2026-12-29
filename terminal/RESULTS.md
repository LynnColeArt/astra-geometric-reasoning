# Terminal retrieval and polarity on frozen GPT-2 proofs

**The model's attention usually identified the right terminal clause even when its verdict was wrong.** Deterministic evaluation of the attended clause corrected 223 of 225 errors in exact unfamiliar-language proofs. Redirecting six heads to the correct clause while keeping neural evaluation corrected 15 and broke 11 previously correct answers.

## The 588 exact unfamiliar-language proofs

We held binding and traversal at the earlier traversal-substitution setting. Each condition used the same proof tokens, including the Answer delimiter. The denominator is the exact-proof subset of 768 trials from 64 graphs, both subjects in both orders, and three BTR checkpoints.

| Final operation | Correct | Accuracy | Fixed | Broke |
|---|---:|---:|---:|---:|
| Original neural verdict | 363 | 61.73% | — | — |
| Deterministic choice of terminal clause, six heads | 367 | 62.41% | 15 | 11 |
| Same restriction across all heads | 353 | 60.03% | 23 | 33 |
| Deterministic polarity using original attention | 584 | 99.32% | 223 | 2 |
| Deterministic category match and polarity | 588 | 100% | 225 | 0 |

The six-head retrieval change was +0.68 percentage points (95% interval −2.27 to +3.74). The polarity change was +37.59 points (+29.88 to +45.31). These paired intervals resample template clusters 10,000 times, keeping related trials and seeds together. They describe these frozen checkpoints and the observed exact-proof subset.

| Seed | Exact proofs | Original correct | Retrieval correct | Polarity correct |
|---|---:|---:|---:|---:|
| 1701 | 184 | 131 | 130 | 182 |
| 6019 | 195 | 127 | 128 | 195 |
| 23887 | 209 | 105 | 109 | 207 |

The original model failed on 89 of 283 affirmative and 136 of 305 negative examples. Polarity substitution solved 283 and 301 respectively. The original failure also affects affirmative rules. In language-0251, variant 0, seed 1701, Otto's proof ended at haq. All six attention heads favored “Each haq is dry.” The original False verdict persisted after retrieval substitution. Deterministic polarity returned True.

## Why this localizes a failure only partially

The neural network has no explicit clause-index output. We read its unmodified attention over the two terminal clauses at the final period and summed the mass differences across the six development-selected heads. The winning clause matched the proof's terminal category on 584/588 trials, including 223/225 original errors. An exploratory single-head check found that 5.5 alone agreed on all 588. This is evidence that the appropriate rule can be located from the attention pattern. It cannot establish that the network uses that clause in exactly this way.

Redirecting those heads to the competing clause lowered accuracy to 261/588. Blocking both clauses lowered it to 299/588. The interventions influence verdicts. There are also indirect paths through earlier hidden states. On the exact familiar primary proofs, the neural readout was already correct on 1,531/1,531. Forcing all heads to the correct clause lowered this to 1,499, illustrating collateral effects of broad intervention.

The symbolic polarity function returns False for a leading No or the phrase “is not” and True for the affirmative forms. It uses the winning clause's text without consulting the correct category or answer. This replaces interpretation and the final Boolean output together. The experiment cannot distinguish failure to encode polarity in the value vectors, failure to combine it with the proof, and a final True/False projection error. The joint condition uses the last generated category to choose the rule and applies the same function. Perfect joint accuracy on exact proofs follows from the grammar and serves as a consistency check.

## Coverage

All 4,608 rows reproduced their archived generation, traversal call count and baseline verdict. The main contrast is conditional on a correct proof. These counts show how far the result extends.

| Sample | All | Matching terminal rule | Exact proofs | Original correct on exact | Retrieval correct on exact | Polarity correct on exact |
|---|---:|---:|---:|---:|---:|---:|
| BTR unfamiliar | 768 | 651 | 588 | 363 | 367 | 584 |
| BTR familiar | 1,536 | 1,531 | 1,531 | 1,531 | 1,531 | 1,531 |
| BTR depth 5–8 | 1,536 | 1,523 | 1,485 | 1,485 | 1,479 | 1,485 |
| TR familiar | 768 | 746 | 492 | 490 | 492 | 492 |

BTR emits the starting category. TR skips it. A matching terminal rule requires a complete final category with an identifiable rule, even if earlier steps were wrong. In unfamiliar language, 34 rows lacked a verdict and another 83 had no qualifying terminal category. On the 651 matched rows the original, retrieval and polarity scores were 398, 400 and 596. Counting all 117 abstentions as failures yields 596/768 (77.60%) for polarity. The 99.32% result applies only to exact proofs. In scores.csv total rows, the baseline includes all original predictions and the substitutions count unmatched cases as failures.

## Reproduction and controls

We verified six checkpoint hashes against binding/checkpoints.sha on golden-goddess. FP32 models remained frozen. The original traversal router and native subject selection ran unchanged. The new observer takes a branch from the cache only after the model emits the delimiter. It recomputes the last period and delimiter with those tokens fixed, leaving the earlier cache and the original decoder untouched. A late-only control recomputes the delimiter alone. In all conditions only the final binary prediction is scored.

We chose the six heads with the largest mean matching-minus-competing clause attention at the final period on the first 64 development quartets. All three BTR seeds shared the same six highest-ranked heads, 6.9, 5.5, 7.10, 7.1, 5.1 and 7.2. Rule spans include their final periods. For retrieval we match the last generated category to the subject of a rule about the queried property. At each edited query and head we redirect the combined attention mass of both clauses entirely to that clause, preserving relative neural weights inside it and leaving other weights unchanged at that layer. The foil uses its competitor. The block masks both and renormalizes. No label or reference proof enters the choices.

A preliminary depth run caught an early stop at depth-0118 variant 3. Replaying that nonterminal period without its previous traversal intervention was invalid. We reran depth, required the unmodified delimiter replay to agree everywhere with a verdict, and required the two-position replay to agree wherever an actual terminal rule could be matched. Unmatched rows are excluded from the paired intervention analysis. Raw values outside that eligibility condition have no causal interpretation.

The host PyTorch build warned that GB10 capability 12.1 exceeds its advertised 12.0 maximum. The study checks generated strings, verdicts and traversal call counts against archived rows, and checks both replay margins on eligible rows. Run `python3 terminal_score.py` in the archive root with NumPy to verify records and regenerate scores.csv, contrasts.csv and heads.csv. The score entries are counts. The exact subset is the principal comparison. The wrong subset contains the original errors among those exact proofs.

For GPU replication use the same host layout as substitution/RESULTS.md, with an empty output directory beside astra-binding, the archive's Python sources, panels.json and the GPT-2 weight link. Run terminal_eval.py to regenerate terminal_dev.json and terminal_run.py for evaluation in the yue2 environment with OMP_NUM_THREADS=5. Copy the resulting *-terminal.csv files into terminal/ for scoring. In the raw records, pick is the rule index from the emitted category, proxy is the original attention winner, and the h columns give clause 1 minus clause 0 attention. Intervention margins are True minus False logits.
