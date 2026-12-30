# Dual boundary protocol

## Architecture

The experiment ran on golden-goddess using the three frozen GPT-2 BTR checkpoints and their selected traversal adapters from the split study. The data, sign flips and level of generalization follow the [previous study](../tokens/METHODS.md). Input hashes are in inputs.sha. We trained two versions from matched initialization for each checkpoint. Shared keeps traversal active at every position. Isolated removes traversal's key update at both types of marker for the final verdict query, then applies the polarity update. It leaves category and prompt keys, all values, queries and output projections, and downstream prefix states unchanged. The affected heads are 5, 7, 9 and 10 in zero-based block 8. Each trained model is evaluated again with no restoration, deduction only, terminal only and both. Only the within-model switches hold every learned parameter fixed.

Both variants learn two separate 768-element additions to the period embedding. One is used after intermediate categories and one after the final category. The verifier also learns a rank-one polarity adapter with 4,096 weights across Q, K, V and O for the Answer query. Both offsets start at zero. A 769-parameter binary gate chooses which marker to emit. This is a hierarchical decoder. The frozen language head proposes a category token or a boundary using its original period token, then a trained classifier assigns the boundary type. It needs no new vocabulary rows. Each deployed path adds 6,401 parameters beyond the existing traversal model. An alternative gate is saved for each verifier.

## Training

The 1,024 training prompts and 192 validation prompts use familiar grammar. We first fit both marker embeddings and the polarity adapter with binary verdict cross-entropy on verified proofs. Causal forward passes cache the frozen prefix through the first category. Training uses AdamW with learning rate 0.003, weight decay 0.01, gradient clipping at 1, seed 1701, batches of 64, and 12 epochs. Each run selects minimum familiar validation loss, with epoch zero eligible.

We then freeze the selected verifier and train two separate logistic gates with binary cross-entropy on verified boundaries. All provisional boundaries, including the last, receive the same deduction embedding during gate fitting. A classifier never sees a terminal embedding before deciding. Each gate takes the layer-normalized block 11 residual without learned affine scaling. Direct reads the last category token before the proposed boundary. Preview reads the provisional deduction marker and can replace it with the terminal marker. Each gate starts at zero, trains for 12 epochs on independently shuffled boundary examples in batches of 128 with the same optimizer settings, and selects its own minimum validation loss. Gate supervision signals whether the current category ends the verified proof. No polarity label, gold depth, future activations or Answer logit is a gate input.

## Inference and scoring

In autonomous modes the decoder uses only the prompt. Greedy FP32 generation masks Answer in the vocabulary until the gate stops. A positive logit chooses terminal, otherwise the deduction marker is fed back. The two policies share their common continuation in the evaluation code. Computing later tokens for a still-active policy cannot change the other one's earlier stop. The selected terminal embedding is applied when the verifier replays that prefix through Answer. Unfinished trajectories at the 32-token limit fail. The marker choice is autonomous, and the verifier performs a second computation on the selected prefix.

The supplied mode uses the verified path and boundaries. Matched mode uses the previous frozen traversal model's exact generated token IDs and stop locations. It measures verifier differences independently of autonomous decoding. The earlier terminal-only verifier is a historical reference with a different stopping procedure and parameter count. The autonomous proof metric requires an exact token path, including termination. The verdict metric includes failures. Joint success requires both. A sign pair needs two correct verdicts for one subject, and a quartet needs both subjects under both assignments of the terminal signs.

Teacher-forced gate accuracy uses every decision on the verified path. Terminal recall is the fraction of actual final positions labeled terminal. False stop rate is the fraction of nonfinal positions labeled terminal. First-error analysis follows the actual generated trajectory up to its first deviation. A wrong token, including an extra or missing separator, is a traversal error. A correct prefix followed by an incorrect gate decision counts separately as premature or missed termination. The depth statistics in summary.csv instead count final emitted markers, so later mistakes can compound.

The four withheld constructions appear on 64 graphs, two subjects, two sign assignments and three base checkpoints, giving 3,072 trials per condition. The familiar control adds 1,536. The study reuses previously examined constructions. Paired intervals take 10,000 bootstrap draws of 64 graph IDs, retaining every associated condition, seed and rendering. These estimates are exploratory, conditional on the chosen templates and checkpoints, with no adjustment for multiple comparisons.

## Reproduction

From the archive root with Python 3.11+, NumPy and Matplotlib, run the following.

```sh
OPENBLAS_NUM_THREADS=1 python3 -s dual_score.py
python3 -s dual_diagnose.py
python3 -s dual_plot.py
```

For GPU reproduction, use a fresh sibling of astra-binding on golden-goddess. Copy the root Python files, adapter/adapt-*.jsonl, split/BTR-*-traversal.safetensors, isolation/BTR-*-isolate.csv and dual/inputs.sha into it. Link gpt2.safetensors from astra-tokens. Use the yue2 environment, OMP_NUM_THREADS=5 and PYTORCH_ALLOC_CONF=expandable_segments:True. Check sha256sum -c inputs.sha and run dual_train.py then dual_eval.py, capturing output and errors in train.log and eval.log. The original jobs overlapped training and evaluation of different seeds. Run dual_infer.py --check for each seed to verify the full-sequence implementation. Copy generated CSVs, weights and logs to dual/ in a fresh study copy for analysis. Base checkpoint locations and the Looking Glass dependency are in lg_adapter.py.

The live directory is ~/projects/research-only/astra-dual. From there, use ~/projects/yue2/.venv/bin/python dual_infer.py --seed 1701 --arm isolated "PROMPT" with a complete benchmark-style prompt. Both gates are reported. The displayed marker names show the decision. Token IDs encode marker positions with 13 and the last valid one receives the terminal embedding.
