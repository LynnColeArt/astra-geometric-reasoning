# Astra · Subject binding on golden-goddess

**Explicitly generating the queried subject’s starting category made correct branch selection reliable across all three tested seeds.** On the original different-category name swaps, both answers were correct in 5,871 of 6,000 paired trials (97.85%). The previous gated checkpoints solved 76 of 6,000 (1.27%). Both facts and all rules were unchanged within each pair. On the same-category control, the new binding models answered both questions correctly 98.73% of the time.

In the original Owen/Lily failure (primary-0000, variant 1, seed 1701), the earlier model gave both subjects the trace “vax.” and answered False. The new model generated “fip. map.” and True for Owen, then “vup. vax.” and False for Lily.

## Where the earlier models failed

Before retraining, we intervened on the three previous gated checkpoints. We gave one category after the prompt, then let the model complete the proof and answer. Each row covers 12,000 prompts across three checkpoints. The opposite branch implies an incorrect answer to the original question.

| Supplied category | Followed supplied branch to its answer | Exact remaining trace |
|---|---:|---:|
| Correct starting category | 97.36% | 95.29% |
| Opposite starting category | 97.33% | 95.28% |
| Correct first successor | 98.97% | 97.93% |
| Opposite first successor | 98.86% | 97.82% |

With the same prompt, 94.91% of trials followed both the correct and the deliberately wrong root to their respective answers. The first-successor control matches the old training format. At depth two it leaves only readout. These interventions show strong conditional traversal in the familiar grammar. They do not identify separate neural circuits.

## Matched training

Both arms trained on 8,000 quartets, with the two names queried in both fact orders. Both used distinct traversal, termination and answer losses, including the same auxiliary answer classifier. BTR adds a separately scored starting category before traversal. TR omits that step. The models had the same pretrained GPT-2 124M weights, batch order within seed, 1,000 updates and FP32 vocabulary projections. Each BTR run received 84,894 additional binding tokens. Both arms received 169,986 traversal tokens. Mean training time was 204.6 s for BTR and 202.9 s for TR.

### Fresh primary test

All steps were generated freely from the question. A complete quartet requires the correct answer for each name in both fact orders. The test contains 1,000 quartets on 232 held-out graph templates.

| Seed | BTR singles | TR singles | BTR quartets | TR quartets | Quartet gain |
|---|---:|---:|---:|---:|---:|
| 1701 | 98.95% | 96.13% | 97.8% | 90.7% | +7.1 pp |
| 6019 | 99.28% | 50.28% | 98.6% | 0.1% | +98.5 pp |
| 23887 | 98.80% | 50.08% | 97.3% | 0.4% | +96.9 pp |
| Mean | 99.01% | 65.49% | 97.90% | 30.40% | +67.5 pp |

The 95% paired template interval for the mean difference was +66.67 to +68.29 points. It reflects 10,000 resamples of templates conditional on these three seeds. The spread between control runs is substantially larger. The strong control seed shows that explicit binding supervision was not necessary for every run.

### Stage diagnostics

| Diagnostic | Result for BTR |
|---|---:|
| Exact starting category | 12,000/12,000 |
| Exact trace and correct answer | 98.18% |
| All four traces and answers correct | 96.33% |
| Correct-length, well-formed trace and delimiter | 98.52% |
| Answer given a verified complete trace | 11,999/12,000 |
| Answer accuracy when queried fact was first / last | 99.02% / 99.00% |
| Missing answer delimiter | 0.09% |

Giving the correct root to TR seeds 6019 and 23887 raised individual accuracy to 97.30% and 96.60%, respectively. This isolates a large recoverable component of their failures. The new BTR model also followed a deliberately wrong supplied root to its corresponding answer about 99% of the time. Downstream steps remain vulnerable to a wrong starting fact.

## Transfer and limits

| Test | BTR quartets | TR quartets |
|---|---:|---:|
| Familiar structures, fresh instances | 99.00% | 31.33% |
| Depths five through eight | 94.73% | 28.47% |
| Same starting category for both subjects | 99.47% | 97.33% |
| Unfamiliar grammar and vocabulary | 19.07% | 5.47% |

On unfamiliar language BTR bound the subject correctly 98.65% of the time, but single-answer accuracy was 50.57%. Only 0.23% of strict traces matched. In an exploratory audit, ignoring standalone indefinite articles raised trace matches to 40.77%. That scoring change leaves answers untouched. Language transfer remains unresolved.

The original replay also changes training examples and losses compared with the old study. The matched comparison estimates the combined effect of the added target, loss and visible starting category. No latent compression or internal circuit substitution was tested. A useful next test would vary grammar and category vocabulary independently, keeping the underlying graphs and subject pairs fixed.
