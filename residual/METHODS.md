# Answer residual decomposition

Golden-goddess ran frozen GPT-2 124M BTR seeds 1701, 6019 and 23887. Reuse the preceding routing study’s property-first cases with exactly verified paths for both original opposite-sign assignments. Match 365 checkpoint × graph × subject units. The two queried signs crossed with the two distractor signs yield 1,460 prompts. Keep the proof tokens fixed, including for the two same-sign edits outside the original data distribution. Donors differ only in the queried sign. Assert equal lengths, masks and initial Answer embeddings. No retraining or new proof search.

Looking Glass reconstructs causal attention on the traversal pass. Recompute Answer against cached pre-Answer keys and values, updating its own query, key and value at every block. At block 8 reproduce restored proof-period keys and isolated QKVO adapter updates. Reapply the frozen final normalization and binary language head after each intervention. All 1,460 unpatched decisions matched the routing study, with maximum margin discrepancy below 0.000115. Self-replays and all-block prefix exchanges reproduced their respective recipient and donor baselines exactly. Attention reconstruction errors were below 0.000017. Base fingerprints matched before and after both GPU runs.

## Contrasts in effects.csv

For recipient residual x, attention update a and MLP update m, the block output is x + a + m. Subscript D denotes donor. All changes affect only Answer. Each later block recomputes Answer against the recipient prefix unless explicitly included in a joint prefix intervention.

* Incoming and outgoing exchange the whole residual before and after the indicated block. Outgoing i equals incoming i+1. Increment is the difference of the two patch effects.
* Prefix exchanges only the earlier tokens’ keys and values for one block. Its query and Answer self key and value remain recipient. The MLP runs on the resulting state.
* Att substitutes a_D and recomputes the local MLP. Mlp substitutes m_D into x + a. Joint substitutes both recorded updates, retaining x.
* RestoreA starts from x_D and restores a, recomputing the MLP. RestoreM starts from x_D + a_D and restores m. Report outgoing donor patch minus restored margin. These are conditional contrasts. Att and mlp report patched minus unpatched recipient margin.
* Input (block −1) is the complete prompt sign effect. Block −2 marks the exploratory follow-up. Pair and outside exchange earlier token caches at 6 and 7 or their complement while evolving Answer normally. Remove_pair is full donor minus outside. Symmetric reversal makes its average equal to pair.

Orient every contrast from negative to affirmative, average both swap directions and both distractor strata, then average across units. Negative_d and positive_d hold the distractor negative and positive respectively. Flips count directed comparisons. Compute 95% percentile intervals from 10,000 whole-graph bootstrap samples of 64 graph IDs preserving checkpoints, subjects and sign settings. Intervals condition on these checkpoints and verified cases, without adjustment for selection or multiple comparisons.

## Replication

From the exported root run OPENBLAS_NUM_THREADS=1 python3 -s residual_score.py and python3 -s residual_plot.py with NumPy and Matplotlib. For GPU replication create a fresh sibling of astra-binding on golden-goddess with the Python sources and residual/inputs.sha. Link gpt2.safetensors and listed input basenames from astra-routing. Verify sha256sum -c inputs.sha. Under the yue2 environment with OMP_NUM_THREADS=5 run residual_run.py and residual_pair.py, capturing residual.log and pair.log. Copy the two logs and *-residual.csv and *-pair.csv to residual/ before scoring. The external hash-pinned Looking Glass installation and base checkpoints remain on the host.
