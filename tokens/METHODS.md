# Matched proof-boundary interfaces

## Design

The experiment on golden-goddess reuses the three BTR GPT-2 124M checkpoints (1701, 6019, 23887), frozen traversal adapters from the [split experiment](../split/METHODS.md), and original training, development, and test prompts. It tests how a verifier consumes a completed proof. A secondary intervention tests whether changing intermediate embeddings alters greedy traversal.

Each arm trains its own polarity adapter from the same initialization. This is the earlier rank-one update to Q, K, V and output projections for four heads in zero-based block 8 (heads 5, 7, 9, 10), activated for the Answer query. Its keys and values cover the entire visible sequence. The underlying model, token vocabulary, decoder projection, and traversal adapter are frozen. We keep traversal active through the verdict in every arm. This baseline differs from earlier key-restoration and text-handoff conditions.

All systems retain the same number of sequence slots, the same Answer location, and the same prompt punctuation. Dedicated markers are learned 768-dimensional input embeddings local to proof boundaries. They begin at the period embedding via a zero-initialized offset. They never add an output class or change the global period embedding.

| Code | Input at proof steps | Input at terminal slot | Parameters |
|---|---|---|---:|
| period | Period | Period | 4,096 |
| answer | Period | Period, with a learned offset on the following Answer embedding | 4,864 |
| deduction | Shared learned marker | Same learned marker | 4,864 |
| terminal | Period | Dedicated learned end marker | 4,864 |
| continuous | Period | Transferred state plus learned bias | 4,864 |

The answer control isolates whether a comparable improvement follows simply from having an additional 768 trainable parameters at readout. The continuous system takes the last category token's residual after block 11 before final layer normalization, centers and normalizes across channels, and scales it by the standard deviation of the frozen period embedding. It adds a learned bias initialized to zero, then the usual positional embedding. No period embedding enters that final verifier slot. This is one continuous interface, with a different initialization from the learned markers. It retains the ordinary transformer prefix and uses no trainable projection matrix. The offset_only control zeros the transferred vector at evaluation. The opposite control substitutes a state from the paired sign-reversed prompt while leaving the recipient prefix untouched. With supplied proofs the two category sequences match. With generated proofs they can differ.

## Training and evaluation

All 15 fits use the same 1,024 familiar prompts and verified proof tokens. Only the binary verdict cross-entropy supplies gradients. AdamW uses learning rate 0.003, weight decay 0.01, gradient norm cap 1, 16 batches of 64, 12 epochs and seed 1701 for initialization and batch order. Epoch 0 is eligible. Lowest binary cross-entropy on 192 familiar validation prompts selects each checkpoint independently. The forward pass caches the frozen prefix through the token just before the first modified boundary, then recomputes the affected suffix through all blocks with FP32 projections.

The main free evaluation replays exact token IDs generated greedily by the frozen traversal model in the previous experiment, up to its own Answer proposal. This lets the verifier locate the terminal slot without consulting labels or the reference length. The proposal uses ordinary periods even for continuous transfer. The learned representations operate during verification. This pipeline separates proposal from verification. It still generates a visible category sequence. A supplied-proof evaluation scores independently verified sequences. A separate feedback run replaces the embedding of every emitted proof period during greedy generation with the deduction marker, before producing the next token. It uses the same selected weights, no oracle stop, a 32-token limit and no forced delimiter. Missing Answer or a missing final period counts as failure.

The 64 held-out graphs cross four previously studied withheld grammatical constructions, two subjects, two sign assignments and three checkpoints, yielding 3,072 decisions per arm. Two familiar constructions yield another 1,536 controls. Each graph appears in every condition. Joint success requires an exact generated proof and correct verdict. Pair and quartet scores require correct verdicts under sign reversal for one subject and both subjects respectively. Paired 95% percentile intervals resample the 64 graphs 10,000 times, with the three seeds and all variants retained together. These descriptive intervals condition on those checkpoints and constructions, without adjustment for multiple comparisons. The withheld families have been examined in previous studies.

## Looking Glass

Using verified sequences, we record the residual at the terminal position after each of 12 blocks. Looking Glass independently reconstructs masked causal attention with the prefix cache. We fit centered linear ridge probes separately for each interface and block on the 1,024 familiar training prompts. Targets are the final category (284 training classes, unseen classes count as errors) and the sign of the queried claim. A fixed label shuffle supplies a negative control. Regularization is 0.1 times the mean feature Gram diagonal. Block 7 is the pre-adapter comparison identified in the previous experiment. This readout uses only terminal slots for fitting, unlike the previous study that pooled all periods. The Answer control has identical terminal states to ordinary punctuation by causality. Probe accuracy measures linear decodability and cannot establish which features the model uses.

## Reproduction

From the extracted archive root, run the following commands with Python, NumPy and Matplotlib. No GPU or base checkpoint is needed to rescore the archived runs.

```sh
OPENBLAS_NUM_THREADS=1 python3 -s token_score.py
python3 -s token_probe_score.py
python3 -s token_plot.py
```

For GPU replication, use a fresh sibling of astra-binding on golden-goddess. Copy the root Python scripts, adapter/adapt-*.jsonl, split/BTR-*-traversal.safetensors, isolation/BTR-*-isolate.csv and tokens/inputs.sha into it. Link gpt2.safetensors from astra-boundaries for initialization. Use the yue2 virtual environment with OMP_NUM_THREADS=5 and PYTORCH_ALLOC_CONF=expandable_segments:True. Verify sha256sum -c inputs.sha, then run token_train.py, token_eval.py and token_trace.py in that order, redirecting output and errors to train.log, eval.log and trace.log. The original runs overlapped independent jobs after each training seed finished. Run token_infer.py --check for a prompt-only smoke test. Move the output CSVs, selected token weights and logs to tokens/ in a fresh study copy to rerun the analysis. Model locations and the Looking Glass dependency are in lg_adapter.py.

The host working directory is ~/projects/research-only/astra-tokens. For inference there, run ~/projects/yue2/.venv/bin/python token_infer.py --seed 1701 "PROMPT" with a complete benchmark prompt. Output proof strings display periods to show the underlying proposal tokens. Each arm's internal verifier inputs follow the table above.
