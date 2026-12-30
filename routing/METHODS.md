# Independent sign edits and activation interchange

## Population

Use GPT-2 124M BTR checkpoints 1701, 6019 and 23887 with the frozen global traversal adapter, learned deduction and terminal offsets, restored proof-period keys at Answer and isolated polarity adapter. Select checkpoint × graph × construction × queried subject cases with exact deterministic stops for both original assignments. The preceding experiment verified these generated paths against the prompt graph and reference tokens. Require the same proof for both. Exclude one-sided and failed pairs. Freeze the verified token sequence for every edit. No new training or autonomous traversal on edited prompts.

## Counterfactuals

Identify the terminal rule for the proof's last category and the rule for the other category. The former is called queried, the latter distractor. Generate (−,−), (−,+), (+,−), (+,+) in that order with original grammar, order, facts, question and proof. Check both opposite-sign prompts byte for byte against archived examples. Same-sign worlds are outside the original generator's distribution. In conditional, relative and each wording an edit also changes token count. Its total effect includes the positional change. Property-first and exception contrasts preserve length.

The score is the True minus False logit margin. For each role, swap only that role from negative to positive at each setting of the other sign. Average those two differences for the input effect. For activation effects, subtract the recipient margin from the patched margin, reverse the sign for positive-to-negative swaps, and average both directions and both settings. Positive means the edited role being affirmative pushes toward True. Ideally only the queried role matters. Effects are logit units. They can interact, overlap or cancel and should not be summed as shares. The input queried effect minus distractor effect equals the original opposite-sign margin contrast.

## Interventions

Looking Glass reconstructs masked attention in the unmodified traversal pass. Extract the post-block-7 residual and replay the isolated Answer path at zero-based block 8. Each intervention starts from an unmodified recipient.

* terminal exchanges only the terminal period residual entering block 8. Recompute its own causal path through blocks 8–11 and propagate its changed keys and values into the verdict, including the key isolation and adapter operations. Keep all earlier tokens fixed.
* O exchanges a head's attention output vector before the linear projection, including its contribution through both the base and low-rank output maps. KV exchanges its entire key and value sequence with donor mask and recipient query. K and V exchange one stream alone only for equal-length inputs. Missing cells are deliberately unavailable. termK and termV exchange only the terminal marker key or value for all forms.
* Each patch is performed separately on heads 5, 7, 9 and 10 and jointly on all four. Ocontrol exchanges heads 0, 2, 4 and 11 together. Only the Answer computation is altered by head interventions. Recompute the block MLP and all subsequent Answer states. No output weights are edited.

The baseline must match the deployed adapter to 0.0005 logit units, the self-donor terminal replay to 0.001, and both archived decisions and their margins to 0.001. Check all attention reconstruction errors below 0.001 and restored base fingerprints against the prior run.

## Files and uncertainty

The raw tables contain one row per sign cell with recipient base margin and patched margins. Effects report trial-weighted means and percentile intervals using 10,000 draws of 64 graph IDs with replacement, preserving all seeds, subjects and constructions on each graph. These intervals condition on these checkpoints and the verification filter, with no multiplicity correction. The positive column is the fraction of four-cell units with positive average effect. Flip is the fraction of recipient decisions changed. Other-negative and other-positive condition on the unedited sign. Full K and V pooled rows cover only aligned forms. Seeds and cells contain seed breakdowns and unpatched cell means.

From the archive root run OPENBLAS_NUM_THREADS=1 python3 -s routing_score.py and python3 -s routing_plot.py with NumPy and Matplotlib. For GPU replication on golden-goddess, use a fresh sibling of astra-binding with the Python sources, inputs.sha, gpt2.safetensors and listed basenames from astra-factorial. Verify sha256sum -c inputs.sha. Run routing_run.py under the yue2 environment with OMP_NUM_THREADS=5, logging to routing.log. Copy the log and *-routing.csv files into routing/ before scoring. Base checkpoints and the hash-pinned Looking Glass dependency remain on the host.
