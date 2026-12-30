# Oracle termination substitution

We used the isolated dual-boundary system from the [preceding study](../dual/METHODS.md) on golden-goddess. The three frozen BTR models, their traversal updates, marker embeddings, polarity adapters, block 8 key restoration and original direct gate were reused verbatim. Input checksums are in inputs.sha. Only new 769-parameter binary gates were optimized.

## Common trajectories

We forced continuation through 32 greedy tokens per prompt, masking Answer and inserting the learned deduction embedding at each proposed period. At every candidate we saved the normalized last-block residual from the category token immediately before that marker. All policies see the same token stream. Each keeps a prefix ending at its first positive decision. The verifier substitutes the frozen terminal marker at that final slot and evaluates the same Answer query. Identical cuts share one computed margin. A missing decision means abstention, which fails all unconditional metrics. Each decision uses its current prefix only. Forced continuation after a policy would stop has no influence on its previous states.

The deterministic rule parses the synthetic prompt using the known grammar templates. It binds the asked name to its fact, verifies successive category edges, and checks whether the current category has a rule about the queried property. It discards the sign of each terminal rule. The model alone supplies the verdict. A backwards reachability check identifies categories from which completion is still possible. The oracle is a privileged symbolic parser for this benchmark. It does not repair generated tokens or choose an answer. Test labels and reference proofs enter only the independent scoring audit.

## Policies

* Learned uses the original direct classifier trained on verified proofs.
* Oracle stops at the first valid terminal category and abstains on unreachable trajectories.
* Trajectory uses a newly fitted linear classifier with the same input features, capacity and positive-logit threshold as learned. Its training set comprises all candidate positions on model-generated trajectories, including failures and overshoots. The label is one only at a valid complete proof.
* Hybrid uses deterministic decisions on viable prefixes. On a dead end, including a broken path, it falls back to the trajectory classifier. Consequently its exact proof and joint scores equal the oracle's by construction. Its additional answers lack a verified proof.

Each new gate uses zero initialization, AdamW at 0.003, weight decay 0.01, gradient norm clipping at 1, seed 1701, minibatches of 128, and 12 epochs. Minimum binary cross-entropy on 192 familiar validation prompts selects the checkpoint, including epoch zero. The 1,024 training prompts also use familiar grammar. The two supplementary runs remove candidates after the endpoint from training only (trim) or both training and validation (prefix). Unsuccessful trajectories remain intact. Different candidate counts also change the number of optimizer steps per epoch.

## Scoring

The 3,072 withheld trials cross 64 graphs, four constructions, two subjects, two sign assignments and three checkpoints. Familiar prompts contribute 1,536 controls. Exact proof requires the precise token sequence and termination. Joint success also requires the correct verdict. Sign pairs and quartets score all verdicts correct for one or both subjects under both signs. Conditional answer accuracy includes only responses and therefore compares different subsets. Paired intervals use 10,000 resamples of whole graphs with associated checkpoints and versions together. These exploratory intervals condition on the selected checkpoints and previously examined templates.

The CPU audit uses the previous verified paths to independently check every graph classification, verifies all policy cuts and common margins, and checks the learned baseline output against its prior live run. The per-prompt CSV contains token IDs, graph states, original and new gate logits, stop lengths, and True minus False margins. The full last-block feature cache is regenerable and remains on golden-goddess.

## Reproduction

From the archive root with NumPy and Matplotlib, run OPENBLAS_NUM_THREADS=1 python3 -s stop_score.py followed by python3 -s stop_plot.py. This reproduces the summaries and figure from the raw logs and predictions.

For GPU reproduction use a fresh sibling of astra-binding on golden-goddess. Copy root Python files, stop/inputs.sha, adapter/adapt-*.jsonl, split/*-traversal.safetensors and dual/*-isolated-*.safetensors into the run directory. Link gpt2.safetensors from astra-dual. Use the yue2 environment with OMP_NUM_THREADS=5. Run sha256sum -c inputs.sha then run stop_roll.py, stop_policy.py, stop_policy.py --trim trim and stop_policy.py --trim prefix. Capture stdout and stderr to roll.log, policy.log, trim.log and prefix.log respectively. Copy the CSVs, logs and trained gate weights into stop/ for scoring. The original run directory is ~/projects/research-only/astra-stop. Base models are external.
