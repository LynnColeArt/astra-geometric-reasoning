# Four-head polarity adapter protocol

The goal was to improve the verdict at the Answer marker while preserving the transformer and proof generator. We used frozen GPT-2 BTR checkpoints 1701, 6019 and 23887 on golden-goddess. The four target heads are 5, 7, 9 and 10 in zero-based block 8. The same-block control uses 0, 2, 4 and 11. Selection of the target group preceded this study.

## Data

The deterministic generator made 256 training graphs (1,024 prompts), 48 validation graphs (192 prompts) and 64 test graphs. Each graph has two subjects with opposite labels. We crossed the queried name with reversal of both terminal signs. A reversal preserves the required category trace. We checked all labels and paths with the graph oracle. Test graphs were rendered in all six evaluation forms. All prompts are distinct. The vocabulary, inclusion rules, question format and depth range of 2–4 stay familiar. Only the signed terminal rules change construction.

Training and validation used All/No, Each with affirmative or negative predicate, always/never, and Members of with affirmative or negative predicate. Test controls reuse All/No and Each on new graphs. The withheld families are conditional, relative clause, property-first required/forbidden, and the “Without exception” construction. Their complete templates were excluded from adapter fitting, validation and original synthetic checkpoint training. The original GPT-2 pretraining corpus may contain these forms. The experiment cannot establish that a decoder will generalize to arbitrary new syntax. Each family here is one paired template with many lexical instantiations. Property-first also introduces new polarity words.

## Training

Every training example supplies the reference category sequence through the Answer marker. We cache the frozen input of block 8 and the later blocks' native prefix keys and values. No parser provides a sign. Only adapter parameters receive gradients from binary cross-entropy over the frozen True and False vocabulary logits. We train 12 epochs, 16 batches of 64 per epoch, with matching batch order across arms, AdamW at 0.003, weight decay 0.01 and gradient norm clipping at 1. Epoch zero is eligible. The lowest validation cross-entropy selects the saved weights independently per seed and arm. Weight hashes before and after training and evaluation establish that original parameters remained fixed.

| CSV arm | Intervention | Learned parameters |
|---|---|---:|
| native | Frozen model | 0 |
| output | Nonlinear residual on the four concatenated attention outputs, bottleneck 8 | 4,096 |
| routing | Rank 2 each on query and key | 4,096 |
| content | Rank 2 each on value and output projection | 4,096 |
| both | Rank 1 each on query, key, value and output projection | 4,096 |
| control | Same as both on four other heads | 4,096 |
| wide | Rank 2 each on query, key, value and output projection | 8,192 |
| global | Same trained weights as both, applied throughout generation | 4,096 |

Low-rank updates share the 256 dimensions of four heads. Query, key and value updates map 768 to 256. Output updates map 256 to 768. A rank-r matrix update uses r × (768 + 256) parameters. For answer-only use, keys and values for earlier tokens are recomputed only for the Answer query. Previously generated states remain untouched. Folding uses W + BA for these projections with unchanged biases. The nonlinear output adapter cannot be folded by that identity. The global test uses a separate copy of block 8 with the combined matrices folded in at every position. It tests the deployment scope of the same trained adapter. We did not optimize that variant for global use.

## Evaluation and files

The supplied-proof test measures terminal decisions in isolation. Free generation uses unconstrained greedy FP32 vocabulary decoding for up to 32 tokens, then compares True and False at Answer. Missing verdicts count as incorrect. Answer-only arms share a single native proof generation. The global model generates its own. Trace means exact proof through the delimiter, joint requires both proof and answer correct. Flip pair requires both answers right when both terminal polarities reverse. Quartet requires all four answers right. Summary rows with seed all pool the three checkpoints. Uncertainty intervals resample the 64 test graphs 10,000 times, preserving within-graph dependence across wording, signs, subject and seed. They are conditional on the templates and checkpoints.

The archive includes all 18 selected adapter files, their curves, data hashes, test records and aggregate CSVs. Each safetensors file requires its matching base checkpoint. For CPU scoring run `python3 four_score.py` and `python3 four_plot.py` from the archive root with NumPy and Matplotlib. For GPU replication in a fresh sibling directory of astra-binding on golden-goddess use the archive's Python sources and the same GPT-2 link and pinned Looking Glass loader as the earlier studies. Run adapter_data.py, four_train.py and four_eval.py in that order with the yue2 environment and OMP_NUM_THREADS=5. Copy outputs into adapter/ before scoring. The host PyTorch build warned about GB10 compute capability 12.1 exceeding its listed maximum of 12.0.
