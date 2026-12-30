# Block 6 and 7 role interventions

## Cases and control path

Golden-goddess ran the frozen BTR GPT-2 checkpoints 1701, 6019 and 23887. Reuse the 365 checkpoint × graph × subject units from the residual study with exact verified proofs for both original property-first assignments. Cross the two signs independently to obtain 1,460 prompts. Hold the verified proof sequence fixed, including for same-sign counterfactuals outside the original generator distribution. For each recipient, flip only the queried sign. Assert that every token ID outside that one position, all role labels, lengths and initial Answer embeddings match.

Use Looking Glass on the shared traversal pass, then replay Answer with the previous restored keys and isolated adapter at block 8. The only token recomputed downstream is Answer. Prefix states remain fixed. Parallel lanes share the prefix and have a diagonal mask on their Answer tokens to prevent cross-lane attention. Unpatched margins matched the archived residual run exactly at CSV precision. Maximum batched control discrepancy was below 0.00036 logits. Attention reconstruction errors were below 0.000017. Self lanes, role reconstruction, full-output patch versus the previous attention patch, and joint K/V prefix versus the prior two-block experiment all passed 0.001 tolerance. Both runs reproduced the original base fingerprints.

## Roles and operations

Each terminal rule has separate sign, category and frame spans. Frame includes remaining wording and punctuation. Other roles are implication rules, subject facts, question including newline, earlier proof categories, earlier proof periods, final category, final period with its learned terminal offset, and Answer itself. Check the partition against the tokenizer and actual generated layout. Also evaluate the two complete terminal rules, the entire prefix excluding Answer, and all positions. Aggregate roles overlap. Each of 18 masks is tested for 12 individual heads and their joint swap, independently at each block for each operation.

* K substitutes donor keys at masked positions, holds the recipient query and values fixed and recomputes the full softmax.
* V substitutes donor values at masked positions under the recipient attention weights.
* O replaces the selected positions’ sum of attention probability times value with that sum from the donor forward pass. It includes the donor's query and normalization. A shift assigned to a position can therefore reflect redistribution of attention from elsewhere. Pass the difference through the corresponding columns of the frozen output projection once. Keep the bias fixed. Check that the 14 contributions sum to the original head output. No model weights change.

Recompute the local MLP and subsequent Answer blocks. The exploratory follow-up jointly patches both blocks, using the updated Answer state in block 7. Selected means heads 0 and 8 in each block. Others means the remaining ten per block. Joint means all heads. Both means final category plus final period. Sign is the queried polarity token.

## Statistics and files

Subtract recipient margin from patched margin. Reverse the sign for affirmative-to-negative swaps. Average both directions and distractor settings within a unit, then pool units. Flips count directed decisions changed. The negative_d and positive_d columns condition on the distractor. Use 10,000 paired bootstrap resamples of 64 graph IDs preserving all seeds, subjects and conditions. Low and high are percentile intervals. Simultaneous bands use the 95th percentile of the maximum absolute bootstrap deviation from the observed mean across all 1,404 sweep columns or separately across 54 follow-up columns. Follow-up selection used the same data. Intervals condition on these checkpoints and verified cases.

From the archive root run OPENBLAS_NUM_THREADS=1 python3 -s headroles_score.py and python3 -s headroles_plot.py with NumPy and Matplotlib. For GPU replication use a fresh sibling of astra-binding on golden-goddess, the Python sources, headroles/inputs.sha, gpt2.safetensors and input basenames linked from astra-residual. Run sha256sum -c inputs.sha. Use the yue2 environment with OMP_NUM_THREADS=5 to run headroles_run.py and headroles_joint.py, capturing heads.log and joint.log. Copy logs and *-heads.csv and *-joint.csv into headroles/ before scoring. The model checkpoints and hash-pinned Looking Glass dependency remain on the host.
