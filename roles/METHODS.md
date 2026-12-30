# Token-selective key restoration

The golden-goddess evaluation uses the previous study’s exact token IDs for both generated and supplied proofs, frozen BTR checkpoints and six selected adapters. Each model contributes 1,024 withheld and 512 familiar examples in each mode. The withheld examples cross 64 graphs, four terminal constructions, two queried subjects and reversal of both terminal signs. A sign pair requires both verdicts for one subject. A quartet requires all four verdicts. Joint success requires an exact generated proof and a correct verdict.

At the Answer query in block 8, replace traversal's projected keys for selected positions with the frozen keys from the same normalized inputs. Then apply the polarity adapter as usual. Only heads 5, 7, 9 and 10 have traversal updates. Queries, values, output projection, and later-layer prefix states retain traversal. No verdict labels or proof correctness indicators are used to select positions. Position masks use the known synthetic templates. They are a diagnostic intervention.

Tags 0–7 in the raw CSVs denote both subject facts, all intermediate implications including distractors, the positive terminal rule, the negative terminal rule, the question, the newline, proof tokens and the Answer marker. Each sentence includes its leading space when present and final punctuation. The proof span includes generated punctuation exactly as emitted. Reassembling prompt spans must exactly reproduce the full prompt token IDs. Each example contains one rule of each sign.

We test each role alone and in four unions. Terminals combines the signed rules. Boundary includes question, newline and Answer. Context includes facts and all rules. Suffix is its complement. Each target also has a complement and one random equal-token-count control sampled without replacement from all nonpadding positions using a shared random ordering per row. The controls match token counts but not position or contiguity. Comparisons with these controls are descriptive. The all and none endpoints reproduce key-only restoration and shared heads respectively.

The paired intervals use 10,000 multinomial resamples of 64 graphs, keeping all checkpoints, phrasings and sign assignments together. They are exploratory, unadjusted for multiple comparisons and conditional on these checkpoints and reused templates. The last_added contrast measures the effect of restoring the target after every other token has already been restored.

## Exploratory proof analysis

After observing the proof effect, we ran a second sweep on the same sequences. We divided the span into period tokens (GPT-2 ID 13) and remaining tokens, then grouped consecutive non-period tokens into category spans. The first and last spans can coincide for truncated generations. Last item means the last category and final period. Earlier items are the complement inside the proof. The first and last piece of the last category can coincide when the tokenizer uses one token. These are positional descriptions of emitted tokens, including malformed proofs.

## Reproduction

From the extracted archive root, run OPENBLAS_NUM_THREADS=1 python3 -s role_score.py and python3 -s role_plot.py for CPU verification with NumPy and Matplotlib. The audit checks all endpoint decisions against the previous study, verifies the proof and baseline logits agree across sweeps and compares the frozen model fingerprints.

On golden-goddess, use a fresh sibling of astra-binding. Put the root Python scripts, roles/inputs.sha, adapter/adapt-test.jsonl, isolation/BTR-*-isolate.csv and the six traversal and polarity weights from split/ in that directory. Link gpt2.safetensors from astra-isolation for initialization. Run sha256sum -c inputs.sha, then role_eval.py followed by role_eval.py --detail with the yue2 virtual environment and OMP_NUM_THREADS=5. Capture stdout and stderr in roles.log and detail.log. Copy the resulting logs and CSV files to roles/ in a fresh study archive for scoring. Raw columns hold True minus False logit margins. Original runs are in ~/projects/research-only/astra-roles. Base checkpoints remain external.
