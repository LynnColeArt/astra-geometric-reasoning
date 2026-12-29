# Replacing subject binding and rule traversal separately

On golden-goddess, deterministic selection of a prompt location restored both operations after we blocked direct access to the relevant source words. We kept GPT-2's learned value vectors, output projections, subsequent layers and decoder. All six 124M checkpoints stayed frozen. Each rollout replaced just one routing operation.

## Held-out primary results

We tested 128 randomly sampled graphs with all four combinations of subject and fact order, repeated across BTR seeds 1701, 6019 and 23887. Each line covers the same 1,536 trials. BTR was trained with explicit binding, traversal and readout supervision.

| Condition | Exact proof | Correct answer | All four proofs and answers correct |
|---|---:|---:|---:|
| Native | 98.18% | 99.35% | 96.35% |
| Block fact reads | 0.46% | 87.30% | 0% |
| Replace binding | **98.18%** | **99.35%** | **96.35%** |
| Block rule reads | 2.47% | 47.53% | 0% |
| Replace traversal | **99.67%** | **99.93%** | **99.22%** |

Binding substitution preserved the exact-proof success or failure of every primary trial. Traversal substitution fixed 28 errors and introduced five. Its gain over native was 1.50 percentage points (paired 95% interval +0.17 to +3.09). The traversal result held across the three seeds with exact proofs at 99.41%, 99.61% and 100%. The high answer rate under fact blocking shows how readily answer-only evaluation can hide a broken proof.

Against the corresponding block, binding and traversal substitutions recovered 97.72 and 97.20 percentage points of exact-proof accuracy. Writing the correct source into a layer-matched random set produced 0.78% and 22.14%. Zeroing the selected heads under the same block produced 3.32% and 2.34%. The deliberately wrong binding address generated the complete other proof 97.14% of the time. Diverting the first traversal read left the original root followed by the entire other branch in 86.78% of trials.

### One repaired proof

In primary-0188, variant 1, seed 1701, Alice starts at beb. The rule from bex offers fax and lop. The latter is a shared distractor, while the prompt says no fax is sour.

| Intervention | Generated categories | Alice is sour? |
|---|---|---|
| Native | beb → bex → lop → vok | True |
| Replace binding | beb → bex → lop → vok | True |
| Replace traversal | beb → bex → fax | False |
| Divert first traversal | beb → zav → nob | True |

The native model selected Alice correctly. Only the traversal substitution repaired this particular error.

## Longer proofs and unfamiliar wording

| BTR condition | Depth 5–8 exact | Depth 5–8 answer | Unfamiliar exact | Unfamiliar answer |
|---|---:|---:|---:|---:|
| Native | 96.16% | 97.98% | 1.04% | 49.22% |
| Replace binding | 96.09% | 97.98% | 1.17% | 48.96% |
| Replace traversal | 96.68% | 97.92% | 76.56% | 57.16% |

There were 128 depth quartets and 64 language quartets across the same three seeds. At depth 5–8, blocking rule reads left zero exact proofs. Replacing traversal restored 1,485/1,536. Compared with native it repaired 55 and broke 47, a difference of +0.52 points (95% interval −1.76 to +2.80). The evidence supports recovery at depth. Any advantage over native is uncertain.

The unfamiliar grammar changes names, vocabulary and how rules are phrased. Native binding already produced the right starting category on 97.92% of trials. Replacing traversal increased exact proofs by 75.52 points (68.72 to 82.10) and answers by 7.94 points (1.03 to 15.19). The router knows both grammars. Even ignoring extra standalone indefinite articles, native text matched only 263/768 proofs compared with 588/768 after traversal substitution.

Of those 588 exact substituted proofs, 225 ended in the wrong verdict. Only 363/768 trials had both the correct proof and answer. Across seeds the substituted answer rates were 64.45%, 57.81% and 49.22%. The proof sequence ends at a category. The model still has to interpret the signed terminal rule and map the result to True or False. These data leave open which of those operations failed.

For example, in language-0251, variant 0, seed 1701, Otto starts at hiq. The substituted model generated hiq → wiz → jiz → haq exactly. The prompt says “Each haq is dry.” It answered False to “Otto is dry?”

## Transfer without explicit binding supervision

The three TR checkpoints were trained to emit the first successor directly. We transferred the BTR heads unchanged on 64 sampled primary quartets per seed. In TR the initial decision combines binding and the first rule application, so the binding intervention writes a root representation at a position trained to emit its successor. Traversal substitution can begin only after that first generated successor. Depth-two cases have no remaining hop. Their traversal alternate target equals their native target. The TR test measures transfer across formats, with limited ability to distinguish the two operations.

TR answer accuracy rose from 65.76% to 89.19% under binding substitution. The wrong address reduced it to 8.33%. Exact proofs in the trained short format fell from 64.19% to 2.34% (18/768). A post-hoc decoded-text check explains much of the decline. The model spontaneously emitted the correct root on 626 trials and the exact expanded root-through-terminal-category sequence on **600/768 (78.13%)**, compared with 0/768 native and 3/768 layer-matched random. The three expanded counts were 208, 192 and 200 out of 256. No intervention forced a token. This additional metric is exploratory and does not replace the original short-format score.

TR traversal blocking reduced short proofs to 23.96%, and substitution returned them to 64.06%. It triggered at least once in 62.37% of trials. The first successor remained native, limiting any recovery of upstream errors.

All 4,608 unmodified generations and predictions across both arms matched their archived counterparts. The complete records include 49,152 evaluation rollouts plus the development sweep.

## What was substituted

The previous Looking Glass study fixed the panels on development data. IDs use zero-based layer.head notation. Binding uses 7.8, 9.9, 5.5, 6.7 and 8.3. Traversal uses 6.9, 5.1, 4.11, 3.3 and 11.7. Both include 7.2, 7.10 and 10.10. We reused the GPT-2 adapter and replaced head outputs immediately before each attention output projection.

1. **Binding** looks up the queried subject's fact once, before generation starts. All later decisions are native.
2. **Traversal** waits for the model to finish a category. Its emitted token sequence indexes a prompt-derived successor table. At every recognized nonterminal step, the router chooses that successor. The initial category, continuation tokens, stopping and answer remain neural. An unrecognized category causes no intervention at that step.
3. **Source block** removes both competing category spans from attention at that decision position in every layer. Other positions can still contain indirect information. The block alone leaves native attention over the remaining positions.
4. **Substitution** retains the block and overwrites the eight selected head outputs with their own cached value at the first token of the chosen source. This bypasses learned attention weighting at those positions. It supplies neither output token IDs nor logits. The remaining network sees the modified state through normal residual connections and subsequent cache use.

The router exploits the benchmark's two disjoint chains. It prunes category successors with multiple incoming edges to exclude the shared distractor. That is a strong structural assumption and would fail when a legitimate proof merges paths. Terminal polarity is discarded. The compiler receives only prompt text. Auditing the sampled rows against reference proofs confirmed each address, and 3,072 single-polarity edits left the retrieved categories unchanged, including repeated cases across arms. This checks address selection only. Learned values can encode other contextual information.

The intervention targets the first token at each decision. It does not remove an entire circuit, erase all indirect signals, or establish that the eight heads are individually necessary. It demonstrates functional replacement of a routing step under a specific block. It also adds an external symbolic parser, so improvements do not imply the frozen model learned a new algorithm.

## Protocol and replication

The development sweep used the first 64 dev quartets on BTR-1701. Reading the first token gave 100% binding and 98.44% traversal exact proofs. Averaging the category tokens gave 99.61% and 95.31%, and reading the last token gave 35.94% and 11.72%. We froze first-token reads for evaluation. Development foil and random controls use the mean. In evaluation they use the first token. The development alternate column compares with the entire opposite proof, while evaluation traversal preserves the original first emitted category in the counterfactual target.

Each evaluation sample uses Python random.Random(1701).sample over graph indices, retaining intact quartets. Native, block, substitution, wrong source and one layer-matched random set use identical inputs. BTR additionally includes zeroing. We used greedy full-vocabulary FP32 decoding up to 32 tokens, required exact tokens through the Answer delimiter and then compared True and False logits. Missing answers count as incorrect. Intervals use 10,000 paired template-cluster bootstrap draws, averaging over seeds before resampling. These intervals condition on the checkpoints. Comparisons are exploratory and unadjusted.

The archive contains measured CSVs, a compressed prompt and baseline reference, summary.csv (including per-seed results), paired.csv (differences, gains, losses and intervals) and diagnostics.csv. Mode first denotes deterministic routing. Native is shared by both tasks and appears once under B. Calls count recognized decision opportunities, including in controls. The first field in the metrics is first-category accuracy. Joint requires both exact proof and correct answer, and quartet requires joint success on all four rows.

Run from the archive root with NumPy to reproduce aggregation.

```bash
python3 sub_report.py
python3 sub_diagnostics.py
```

For GPU replication use a fresh sibling of astra-binding on golden-goddess with the archive's Python sources, glass/panels.json copied to panels.json, and gpt2.safetensors linked from astra-matched. Keep the original checkpoint directories and data on that host. The adapter uses the pinned Looking Glass probe from the previous study. The six weight hashes matched binding/checkpoints.sha. The installed PyTorch build warned that GB10 compute capability 12.1 exceeded its listed maximum of 12.0.

```bash
set -e
export OMP_NUM_THREADS=5
p=~/projects/yue2/.venv/bin/python
"$p" check_sub.py
"$p" substitute.py dev 64 1701 native block mean first last foil zero random open
"$p" run_sub.py
"$p" tr_sub.py
```

Place the resulting CSVs in substitution/ to rescore. Passing the original binding records directory to sub_report.py regenerates the compressed reference.
