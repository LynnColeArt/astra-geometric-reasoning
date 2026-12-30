# Independent traversal and polarity training

We reused the three GPT-2 BTR base checkpoints on golden-goddess (1701, 6019 and 23887), the previous four heads (zero-based block 8, heads 5, 7, 9, 10) and the [original split](../adapter/METHODS.md). Each component has 4,096 FP32 parameters, one rank-one update per Q, K, V and output projection across those heads. The transformer and vocabulary projection are frozen. The two components never train on one another's activations or outputs.

* Traversal uses global updates with causal teacher forcing. Full-vocabulary token loss starts after the first category and its period and includes the Answer delimiter. There is no verdict loss. At test time it generates the first category too.
* Polarity learns only from the True/False cross-entropy given the reference proof. Only the answer query is recomputed with the modified attention, including keys and values over the prefix for that query. This imposes no change on proof generation.
* Shared heads (combined) uses traversal throughout and adds polarity at the answer query, with traversal's contextual effects retained. Evaluation reconstructs those states from the generated tokens. Text handoff replays the same prompt and generated tokens through the original base with polarity alone. No label, oracle correction, mixing coefficient or extra training enters either free-generation pipeline.
* The matched joint control trains rank two globally, with the sum of mean traversal and mean binary verdict losses. It matches the total parameter count of the two specialists. Optimization, activation schedule and checkpoint selection differ. The previous rank-one joint run also supervised the first category. Neither comparison isolates loss separation alone.

The 1,024 training and 192 validation prompts use familiar templates. All fits use AdamW, learning rate 0.003, weight decay 0.01, gradient norm cap 1, 12 epochs, 64 examples per batch and seed 1701 for initialization and batch order. The minimum familiar validation loss selects each run independently, including epoch zero. Selection uses traversal loss for traversal and verdict loss for polarity and the joint control.

## Evaluation

Each graph crosses two subjects and two sign assignments. The 64 test graphs use four withheld constructions and two familiar controls, with depths 2–4. Test templates were unavailable to fitting and selection but have been examined in earlier studies. Property-first also changes the polarity vocabulary. The results concern these particular constructions. GPT-2 pretraining may have exposed the model to similar text.

Free generation starts from the prompt alone with a greedy 32-token limit and FP32 projections. We score exact category sequence with termination, correct binary verdict, their intersection, and all verdicts correct within a sign pair or a quartet. Missing termination fails. Given-proof results supply the verified path through Answer. When generated tokens match, the scorer reuses the identical supplied-sequence calculation. The path audit checks the initial category and period, then compares completion on prompts where both systems started correctly.

Intervals use 10,000 paired resamples of graph IDs, retaining all renderings and checkpoints. They quantify graph variation conditional on the three checkpoints and templates. Multiple exploratory comparisons have no multiplicity adjustment. The factorial contrast is the change from adding polarity with traversal minus the change without traversal, measured on the probability scale.

## Reproduction

Run the following from the extracted study root with Python, NumPy and Matplotlib. These checks need no GPU or transformer weights.

```sh
python3 -s split_check.py
python3 -s split_score.py
python3 -s split_paths.py
python3 -s split_plot.py
```

For GPU replication, put the root Python files and adapter/adapt-*.jsonl in a fresh directory beside astra-binding with the original BTR checkpoints under ../astra-binding/BTR-<seed>/final.safetensors. Use the host's yue2 virtual environment with OMP_NUM_THREADS=5. Run split_train.py, split_polarity.py, split_eval.py, split_smoke.py in order, directing stdout and stderr to train.log, polarity.log, eval.log and smoke.log. Move these logs, generated CSVs and weights to split/ in a fresh study copy for the audits. Small numerical differences can change decisions on refitting. The shipped audit compares the native replay with the original study and measures polarity differences.

For inference on golden-goddess, go to ~/projects/research-only/astra-split and run ~/projects/yue2/.venv/bin/python split_infer.py --mode combined --seed 1701 "PROMPT" with a complete benchmark-style prompt. Use --mode handoff for text replay. Weights belong in the working directory for inference. The study archive includes the nine selected adapters and excludes the frozen base checkpoints.
