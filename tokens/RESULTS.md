# Matched proof-boundary experiment on golden-goddess

**The dedicated terminal marker gave the best pooled performance.** It raised verdict accuracy on the same generated proofs from 64.29% to 67.77% and joint success from 56.05% to 59.73%. Most of the gain came from relative clauses.

We trained 15 interfaces across three frozen GPT-2 BTR checkpoints. Every fit learned a new 4,096-parameter polarity adapter. The shared deduction marker, terminal marker, continuous transfer and Answer control each had 768 additional parameters. The same 1,024 familiar training prompts and 192 validation prompts determined all weights and checkpoint choices. Withheld constructions entered evaluation only.

The main comparison gives each verifier exactly the same model-generated sequence. The traversal model proposes a proof through Answer, so its own stopping decision locates the final boundary. The deduction marker replaces all proof periods internally. The terminal marker replaces only the last one. Continuous transfer puts a normalized residual from the last category token plus a learned bias into that slot. The Answer control leaves punctuation intact and learns an offset to the following Answer embedding. A separate live deduction test feeds the marker back during greedy proof generation. These are learned input representations. The frozen output vocabulary and proposal mechanism still use punctuation.

![Generated-proof verdicts and layerwise probes](token-comparison.png)

## Matched results on withheld constructions

Each row covers 3,072 verdicts, crossing 64 graphs, four constructions, both subjects, both sign assignments and three checkpoints. The first column supplies a verified proof. The rest use generated proofs. Both means an exact proof and correct verdict. Quartet requires all four verdicts for the same graph, wording and checkpoint.

| Interface | Verdict given proof | Free verdict | Exact proof | Both | Sign pair | Quartet |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary period | 65.30% | 64.29% | 83.50% | 56.05% | 29.62% | 18.62% |
| Answer offset control | 66.02% | 64.81% | 83.50% | 56.64% | 30.53% | 20.57% |
| Shared deduction marker | 68.03% | 66.89% | 83.50% | 58.69% | 34.64% | 23.96% |
| Terminal marker | 69.27% | 67.77% | 83.50% | 59.73% | 36.65% | 25.91% |
| Continuous state | 64.42% | 63.57% | 83.50% | 55.40% | 28.65% | 19.92% |
| Live deduction marker | — | 66.54% | 83.24% | 58.43% | 34.57% | 23.44% |

## Generated-proof verdicts by checkpoint and wording

| Subset | Period | Answer control | Deduction | Terminal | Continuous | Live deduction |
|---|---:|---:|---:|---:|---:|---:|
| BTR-1701 | 64.55% | 64.06% | 63.87% | 65.62% | 53.61% | 63.38% |
| BTR-6019 | 63.48% | 64.26% | 68.46% | 68.36% | 67.87% | 68.16% |
| BTR-23887 | 64.84% | 66.11% | 68.36% | 69.34% | 69.24% | 68.07% |
| Conditional | 50.52% | 50.39% | 51.56% | 52.34% | 51.30% | 51.04% |
| Relative | 67.58% | 70.05% | 75.39% | 77.73% | 70.31% | 75.65% |
| Property first | 50.52% | 49.87% | 50.13% | 50.00% | 48.96% | 49.87% |
| Exception | 88.54% | 88.93% | 90.49% | 91.02% | 83.72% | 89.58% |
| Familiar | 95.25% | 95.57% | 96.68% | 97.07% | 89.45% | 95.57% |

## What changed

The terminal marker corrected 239 verdicts and broke 132 relative to periods, a net gain of 107 on identical generated proofs. Its advantage was 3.48 percentage points (95% paired graph interval +2.70 to +4.30). Joint success improved by 3.68 points (+2.96 to +4.43). It also gained 2.96 verdict points over the parameter-matched Answer control (+2.02 to +3.91) and 0.88 over the shared marker (+0.26 to +1.53). These intervals resample graphs with checkpoints and constructions fixed. They do not quantify variation on new model seeds or templates.

The terminal marker beat periods on all three checkpoints. Relative clauses accounted for 78 of the 107 net additional correct answers. Conditional and property-first rules stayed near chance. The experiment supports a specialized final input for this verifier, with limited evidence of broader grammatical transfer.

The continuous interface was sensitive to the base checkpoint. Its selected validation accuracy was only 65.10% on 1701. Under verified proofs, removing the transferred state and keeping its bias dropped accuracy from 64.42% to 52.34%. Substituting the opposite-sign state for the same category sequence gave 63.77%. The state mattered, but the small effect of reversing the donor's sign suggests this state alone did not supply most of the signed evidence. The complete prefix remained available. This result concerns a single unprojected transfer scheme.

Feeding the deduction marker back during generation changed exact proof accuracy by −0.26 points (−2.02 to +1.46) relative to the frozen proposal. Five of 3,072 live generations failed the termination check. There is no clear evidence here that the marker improves traversal itself.

## Looking Glass

With verified proofs, after block 7 immediately before the adapted attention, separate linear probes trained on familiar wording gave the following withheld scores.

| Final representation | Category | Sign | Shuffled sign |
|---|---:|---:|---:|
| Ordinary period | 56.18% | 68.88% | 49.15% |
| Deduction marker | 54.04% | 71.06% | 48.60% |
| Terminal marker | 53.12% | 71.65% | 49.12% |
| Continuous state | 58.89% | 66.08% | 49.02% |

Continuous transfer preserved the most accessible category identity at this block, while the terminal marker gave the strongest sign probe. These are separate decoders trained on terminal positions only. They do not establish that category and sign occupy independent circuits. The Answer offset occurs later and cannot change this position.

## Verification and scope

The frozen parameter fingerprints matched across all stages. The main generated paths matched the previous traversal archive exactly. On the first batch of 128 prompts per checkpoint, cached and full verifier calculations agreed on all verdicts under both supplied and generated proofs, with maximum absolute logit error below 0.0004. Prompt-only inference reproduced proofs and verdicts for 24 sampled prompts on 1701 in six modes. Looking Glass attention reconstruction errors were below 0.00002. PyTorch warned that GPU capability 12.1 exceeded its listed maximum of 12.0. An initial cache build exceeded the process memory cap before training. All reported runs completed after compacting the cache and adjusting the local cap.

The full archive includes the 15 selected interfaces, original traversal adapters, scores, paired intervals, training curves, per-example margins and predictions, Looking Glass probe outputs, inference code and METHODS.md. Base transformer checkpoints remain on golden-goddess.
