# Proof-boundary study

## Inputs and traces

We reused GPT-2 BTR checkpoints 1701, 6019 and 23887 and the [previously trained adapters](../split/METHODS.md) on golden-goddess. No transformer or adapter weights were trained. The 1,024 calibration prompts use familiar constructions. The test comprises 64 disjoint graphs, four withheld and two familiar constructions, two queried subjects, and both assignments of terminal signs. Template familiarity here refers to the synthetic training protocols. These test graphs have been examined before.

The traversal adapter is active throughout the proof. The polarity adapter operates only at the Answer query, with the same four heads in zero-based block 8. Looking Glass Trace via lg_adapter instruments all 12 blocks. We explicitly reconstruct masked attention and check the inputs to the output projections. The recorded feature is the unnormalized residual after each block at each separator. The left padding is excluded from positions and attention. The feature has no access to future tokens.

## Probes

Each layer and checkpoint has a separate centered linear ridge readout. The penalty is 0.1 times the mean diagonal of the centered feature Gram matrix. Training targets at each period are the preceding category (355 classes, one-hot) and the correct final True/False answer (±1). The first label asks about token identity. The second asks about polarity of the queried claim, even at nonterminal steps. Ridge fits use FP64, the sign decision threshold is zero, and category accuracy uses top one. We count categories absent from the calibration vocabulary as errors. A second fit uses a fixed permutation of all training boundary labels. No test examples enter the fit. The layer peaks quoted in results are descriptive, selected after looking at these curves.

We test verified proofs first, followed by exact token IDs from the prior greedy traversal runs, including malformed proofs. Generated-proof category targets use the emitted span before each period, with empty or unseen spans counted wrong. Polarity still uses the original problem label. The decoding task can exploit local token identity and does not demonstrate full logical reasoning.

## Causal tests

For a primary counterfactual, change both terminal signs while keeping subject, proof, token count, and all proof positions identical. Exchange the raw residual after block 7 at selected slots, recompute blocks 8–11 and score the recipient’s original label. Controls patch each category’s last token, Answer alone, and the full sequence. The latter must produce the donor verdict. Additional subject swaps and subject-plus-sign swaps use only cases where all separator positions match. The latter preserves the correct label but changes the proof. Endpoints are compared with the earlier verified-proof role study. A whole-state swap can move any information present at the position and does not isolate a one-dimensional sign code.

For alternative separators we replace proof periods with single GPT-2 tokens (semicolon, comma or vertical bar). The categories, prompt, lengths, token positions and Answer marker stay fixed. We test all separators together, earlier ones only, and the final one only. The original probes remain fixed. This measures format transfer under supplied sequences. It does not test autonomous generation in a new syntax. Reduced transfer can reflect a change of representation or unfamiliar format.

The effects table includes paired percentile intervals over 10,000 multinomial resamples of 64 whole graphs, keeping seeds and versions together. They measure variation across those graphs conditional on the models and templates. Comparisons are exploratory and unadjusted. The pair reversal column is restricted to directed examples where both baseline responses were correct. For the sign swaps, reversal means predicting the donor label. The unconditional changed column includes both beneficial and harmful flips.

## Reproduction

From the extracted archive root, run the following with Python, NumPy and Matplotlib. They verify baseline decisions and recompute all summaries and the figure without GPU or base checkpoints.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -s boundary_score.py
python3 -s boundary_effects.py
python3 -s boundary_extra.py
python3 -s boundary_plot.py
```

On golden-goddess use a fresh directory beside astra-binding. Copy the root Python files, adapter/adapt-{train,test}.jsonl, the six split/ traversal and polarity weights, isolation/BTR-*-isolate.csv, and boundary/inputs.sha there. Link gpt2.safetensors from astra-isolation. The Looking Glass dependency and model locations are set in lg_adapter.py. Use the yue2 virtual environment with OMP_NUM_THREADS=5. Verify sha256sum -c inputs.sha, then run boundary_trace.py, boundary_trace.py --generated, boundary_patch.py, and boundary_split.py, capturing both streams to trace.log, generated.log, patch.log, and separate.log respectively. Copy generated CSV, NPZ and log files into boundary/ for analysis. The archived patch output uses subject_swap to disambiguate its subject-intervention margin from the numeric subject ID. The original header was corrected after execution, with no changes to values.

The NPZ arrays are in prompt order with one row per period and 12 block columns. Each block stores category prediction, sign score, shuffled category prediction and shuffled sign score. Patch and separator files store True minus False logit margins. Probes.csv and effects.csv are stratified by checkpoint and wording. Generated.csv records hit counts to allow weighting by actual boundary counts. The transformer checkpoints remain on the host. The GPU logs include PyTorch’s capability warning for the GB10.
