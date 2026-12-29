# Where GPT-2 chooses a subject and follows a rule

Looking Glass on golden-goddess localized two selective groups of attention heads and three heads that influence both decisions. Patching a small group can redirect the whole proof. Removing that group usually preserves the original choice. The evidence supports partial causal separation with overlapping information paths.

## Held-out activation transplants

Each pair has the same facts and opposite answers. For binding, only the queried name changes. For traversal, the question stays fixed and we supply either starting category, even when it conflicts with the name. We then transplant the other member's head outputs into the recipient. A switch means the model initially preferred its own next category and now prefers the donor's, comparing the two distinct first tokens. Every unperturbed BTR choice here was correct relative to its input.

| Heads patched, zero-based layer.head | Binding switches | Traversal switches |
|---|---:|---:|
| Binding · 7.8, 9.9, 5.5, 6.7, 8.3 | 74.30% | 0.35% |
| Traversal · 6.9, 5.1, 4.11, 3.3, 11.7 | 3.64% | 69.26% |
| Shared · 7.2, 7.10, 10.10 | 40.90% | 45.59% |
| Binding + shared | 100.00% | 75.14% |
| Traversal + shared | 91.32% | 99.86% |

The binding group beat the traversal group on binding by 70.66 percentage points (95% interval 68.11–73.13). The traversal group beat the binding group on traversal by 68.91 points (65.92–71.65). Ten random groups per family matched on layer averaged under 0.1% switches. Even the opposite group becomes potent alongside the shared heads. The large joint effects alone cannot establish specificity.

The primary sample contains 238 graphs, both directions and three BTR checkpoints, giving 1,428 observations per decision. Intervals resample template clusters 10,000 times after averaging over seeds, conditional on these checkpoints. Binding effects varied substantially across seeds 1701, 6019 and 23887 (93.9%, 85.5%, 43.5%). Traversal effects were steadier (72.5%, 66.8%, 68.5%).

![Single-head development effects](circuit-map.png)

## Does the proof follow?

At depths 5–8 we intervened once during prompt processing, retained the resulting cache and removed the hooks. The model generated greedily over the full vocabulary for up to 32 tokens. Exact match requires the entire remaining category sequence and answer delimiter. The final answer was scored separately between True and False. Traversal excludes the starting category supplied to the model. The reference is the other chain, so high values measure deliberate redirection.

| Intervention | First donor category | Exact donor continuation | Donor answer |
|---|---:|---:|---:|
| Binding | 597/750 | 563/750 | 580/750 |
| Binding + shared | 750/750 | 705/750 | 718/750 |
| Traversal | 442/750 | 417/750 | 454/750 |
| Traversal + shared | 691/750 | 656/750 | 693/750 |

These are repeated measurements of 125 graphs. A layer-matched random group produced zero exact donor continuations for binding and one for traversal. Replaying recipient activations reproduced native generation.

## Which information moves?

On 110 matched graphs we swapped only the cached value vectors at two fact categories or two rule successors. Keys and prompt text stayed fixed. Only the last decision position was recomputed. Each cell covers 660 trials including both directions and all three BTR seeds.

| Source of exchanged values | Binding switches | Traversal switches |
|---|---:|---:|
| Fact categories, all heads | 100% | 0% |
| Rule successors, all heads | 0% | 99.55% |

For the relevant source, the 13 selected heads switched 94.85% of binding and 98.03% of traversal choices. The remaining 131 together switched 10.30% and 1.52%. In a separate activation test, holding shared outputs at their original values during selective transplants reduced switches from 77.12% to 37.12% for binding and 70.45% to 27.42% for traversal. Interactions with the shared group explain part of the effect.

## The same heads retrieve later successors

We supplied each correct history through the current category at depths 5–8. We swapped the current rule successor with the other chain’s corresponding successor, locating both spans independently inside each padded recipient. This corrects a preliminary run that reused partner offsets despite unequal history lengths. The first-step results were unchanged. The table supersedes all preliminary later-hop estimates.

| Hop | Trials | Binding | Traversal | Shared | Traversal + shared | All 144 |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1,728 | 0.06% | 16.09% | 36.81% | 98.26% | 99.83% |
| 3 | 1,626 | 0% | 16.67% | 40.16% | 99.02% | 99.57% |
| 4 | 1,488 | 0% | 16.94% | 39.05% | 99.40% | 99.53% |

Here we required only equal target lengths and different first tokens, using the first fact order and both subjects. Counts include all three seeds. Switches use all trials as denominator, including native errors. The matched random group produced zero switches. The strong joint effect points to reuse across steps given a correct prefix. Free generation tests the separate question of whether that prefix persists.

## Limits and controls

Zeroing the task-specific heads changed just 1.61% of primary binding choices and 0% of traversal choices. Even zeroing all 13 heads changed only 32.42% and 26.36% on the matched sample. Patching supplies a competing signal. These results establish leverage over behavior, leaving necessity, minimality and the exact paths between heads open. Shared heads could also implement generic category copying. Termination and readout were outside this localization test.

The three TR controls omit explicit starting-category supervision. Their query-only next output already requires traversal. Its two-candidate accuracy was 100%, 50.0% and 51.3%. Supplying a start gave 99.8–100% successor preference and traversal-plus-shared swaps redirected 98.9–99.8%. This input is outside TR's training format. Only BTR gives a directly observable binding decision.

## Design and reproduction

We adapted Relief Looking Glass (932cd4309a74039ce3c16fa36a53be70420fb599) to GPT-2 using its trace, intervention and table machinery. The adapter checks the upstream probe digest. We verified checkpoint hashes against binding/checkpoints.sha. Computation used FP32. PyTorch warned that GB10 compute capability 12.1 exceeds its listed 12.0 maximum. Cache comparisons, attention reconstruction, identity and full-donor tests passed.

We screened 144 heads and 12 MLPs on 63 of 240 development graphs. We averaged the reduction in logit margin divided by native mean margin across BTR seeds. We took the top three heads by minimum effect across tasks, then the five largest contrasts in each direction among the rest. These exploratory group sizes were fixed before primary testing. Patches replaced each selected head before output projection throughout the last ten binding or three traversal input positions, recomputing downstream activations.

We selected one fact order per graph, alternating in blocks, and required equal lengths within each pair for prompts, roots and successors, with distinct initial tokens for the two roots and the two successors. This retained 238/1,000 primary, 125/500 depth and 110/500 matched graphs. Results concern this synthetic subset. They do not establish language generalization.

From glass/ run `python3 ../report_glass.py` with NumPy to regenerate summaries and `python3 ../map_heads.py` with Matplotlib for the figure. The CSV screens use head 12 for MLPs. NPZ files store margins by intervention. JSONL contains generated continuations. B and T denote binding and traversal, and walk denotes the traversal group.

For GPU replication on golden-goddess use a fresh sibling directory of astra-binding, with the archive's Python sources and gpt2.safetensors linked from astra-matched. The original splits and checkpoint weights remain on the host. The adapter uses the pinned Looking Glass probe under ~/projects/third-party-tools and OpenCV from the qwen-experiment-3 environment.

```bash
set -e
export OMP_NUM_THREADS=5
for script in screen families panel_trials rollout routing mediation later_hops report_glass
do
    ~/projects/yue2/.venv/bin/python "$script.py"
done
```
