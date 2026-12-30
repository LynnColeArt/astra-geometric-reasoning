# Selective attention restoration protocol

The frozen GPT-2 BTR models on golden-goddess use the six previously selected traversal and polarity adapters, with no further fitting. The [split study](../split/METHODS.md) defines the data and objectives. We used identical prompts and generated every proof with traversal active, then held the generated tokens fixed for every intervention. Each seed has 64 graphs × 4 withheld constructions × 2 subjects × 2 sign assignments and 512 familiar controls. We also repeated the comparison with supplied proofs.

All 16 subsets of Q, K, V and O are tested in zero-based block 8, heads 5, 7, 9 and 10. Q is the query at Answer, K and V cover all tokens visible to that query, and O is the attention output projection of the four heads. The language head remains frozen. A dash means no restoration. The three conditions are:

* retain removes traversal from each selected projection, then applies polarity. The later layers keep the traversal prefix. This isolates the traversal update at the decision.
* literal restores selected projections to frozen weights by removing traversal and polarity there. Unselected projections retain both. The later layers keep the traversal prefix.
* replay uses the same projection rule as retain but swaps in the frozen model’s prefix keys and values in blocks 9–11 for the same sequence. Replay with all four restored is the earlier text handoff.

The main sweep reconstructs states in batches for efficiency. The separate online check caches block 8 inputs during greedy generation. At Answer it recomputes the original block 8 projections plus polarity, then the final query through blocks 9–11 using traversal's existing prefix cache. It avoids a full second sequence pass but needs extra memory and work. No throughput comparison was made.

Raw CSV fields contain True minus False logits. Each row includes the proof token IDs. Early replay from decoded strings merged repeated periods on six malformed examples. The final evaluation uses regenerated token IDs and checks text, proof correctness, termination and archived endpoint decisions. Only the corrected run contributes to the reported estimates.

Confidence intervals use 10,000 paired graph bootstrap draws, preserving seeds, templates and sign pairs. Marginal effects average the eight paired contrasts that toggle one projection. Single restorations compare directly with the shared condition. These exploratory intervals are conditional on the three checkpoints and four familiar-to-the-researchers test constructions. No correction for multiple comparisons was applied.

## Reproduction

From the archive root, run python3 -s isolation_score.py and python3 -s isolation_plot.py with NumPy and Matplotlib. The scorer checks both endpoints and the traversal-only control against the earlier trial records before generating summary.csv and contrasts.csv. Files named BTR-*-isolate.csv contain full-precision margins and token IDs. Column names use condition followed by the restored subset.

For GPU replication, use a fresh sibling of astra-binding on golden-goddess. Copy the root Python scripts, adapter/adapt-test.jsonl, split/BTR-*-split.csv, the six split traversal and polarity safetensors and isolation/inputs.sha into that directory. Link gpt2.safetensors from astra-split for model initialization. Run sha256sum -c inputs.sha, then isolate.py and isolation_live.py in that order with ~/projects/yue2/.venv/bin/python and OMP_NUM_THREADS=5. Capture stdout and stderr in isolate.log and live.log. Copy the resulting CSVs and logs into the archive's isolation directory before rescoring. The base BTR checkpoints are external. The original run directory is ~/projects/research-only/astra-isolation on golden-goddess.
