# Astra · Frozen reasoning test on golden-goddess

28 December 2026 · GB10 · 3,000 archived pairs and 2,724 independent quartets

**The 124M checkpoint reproduced the headline exactly and failed every primary quartet.** Phase 4b answered True on all 4,000 primary prompts. Each quartet changes the queried subject’s category, an irrelevant subject’s category, or both. Correct answers must reverse only on the relevant change. All neural runs produced valid answers, and no prompt exceeded its context.

| System | Archive strict | Primary singles | Primary quartets | Depth quartets | Language quartets | Warm p95 | Peak allocation¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 4b FP32 | 3,000/3,000 | 50.00% | 0/1,000 | 0% | 0% | 35 ms | 0.89 GiB |
| Phase 4b fixed slots FP32 | 3,000/3,000 | 50.00% | 0/1,000 | 0% | 0% | 7 ms | 0.87 GiB |
| Qwen3.5-9B BF16 greedy | Unrun | 57.25% | 152/1,000 | 7.4% | 7.8% | 426 ms | 20.68 GiB |
| Qwen forced choice | Unrun | 57.275% | 147/1,000 | 7.2% | 9.2% | Shared | Shared |
| First matching rule | 2,347/2,500 unary | 50.00% | 0/1,000 | 0% | 0% | Pooled² | CPU |
| Symbolic oracle | Unrun | 100% | 1,000/1,000 | 100% | 100% | Pooled² | CPU |

¹ Independent run only. Warm p95 uses 32 short requests at batch one. Phase took 198 s at batch 24 and Qwen took 956 s at batch 32 for the same 10,896 independent prompts. Startup is excluded.  
² All six controls combined took 69 µs per prompt at p95, excluding fitting and file I/O.

## What broke

**Competing rules.** In a follow-up on the original C1 wording, a disconnected rule about an unrelated property preserved 500/500 strict pairs in both positions. Giving that same rule the queried property with opposite polarity left 45/500 correct before the rule block and 20/500 near the end. The proof remained valid. This supports sensitivity to irrelevant property matches without identifying the checkpoint’s exact algorithm.

**Feedback.** Suppressing all four hidden-state replacements while retaining their positions changed zero answers on the 6,000 archived and 4,000 primary prompts. The mean absolute change in the True minus False logit gap was 0.681 and 0.545 respectively. These findings leave the training role of feedback open.

**Depth.** Qwen’s greedy advantage over Phase was 15.2 percentage points on primary quartets, with a paired 95% interval of 12.37–17.97 across 232 template clusters. It solved 101/334 at two edges, 31/333 at three and 20/333 at four. All 189 primary disagreements between Qwen modes were exact ties. Greedy picked True and binary scoring broke ties toward False. These results describe direct answers with thinking disabled.

## Decision

Use the symbolic solver for this controlled grammar. Defer Relief extraction from Phase 4b. No tested neural system reliably followed the edits. The proposed geometric loss remains untested. The next causal comparison needs matched training, a shuffled-pair control and newly sealed test instances. These runs establish no claim about general reasoning.
