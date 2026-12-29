# Subject binding on golden-goddess

See binding/RESULTS.md for the findings and binding/ for machine-readable tables. The repository includes earlier Astra runs for provenance. Their prompts, proof targets and quartet definitions differ.

## Intervention before training

Before optimizing any new weights, load the previous three gated checkpoints and verify hashes. Use the 4,000 original primary prompts. Append one category as generated text following the newline, then generate freely until Answer, with a 32-token cap. In separate fresh requests supply the true starting category or the root of the opposite proof. The latter is the root for the relevant-edit partner and may not be a stated fact on this side. Repeat using the first successor rather than the starting category because the prior training traces began with that successor.

A forced-category success means following the selected branch to its signed conclusion. On opposite-root trials that answer is deliberately wrong for the original question. An exact suffix includes every remaining intermediate step in order and the answer delimiter. The successor test at depth two has no remaining intermediate categories. It is a readout-only control there. No future step, sign or answer is given. These are interventions on text, not direct interventions on a hidden circuit.

## Locked training design

Two matched runs per seed (1701, 6019, 23887) use the pinned GPT-2 124M initialization from the previous study. Each seed determines the auxiliary classifier initialization and quartet order. The two arms see identical questions in identical order. They have 8,000 training groups of four examples with both names queried in both fact orders. Each group assigns distinct roots to the subjects. The rule block always includes two opposing property conclusions. The per-subject path to the signed property is unique, checked by forward closure, backward reachability, parser round trip and path enumeration.

BTR emits the initial category, then each intermediate category and an Answer delimiter. TR starts with the first successor. All intermediate targets are positive category names punctuated by periods, with no signed conclusion. Binding and traversal each use a distinct mean full-vocabulary token cross-entropy with weight 1. TR omits the binding target and loss. Both models learn to stop with a delimiter CE weighted 0.25 and read out one answer token with weight 1, plus a 768 → 256 → 2 answer classifier weighted 0.5. The classifier is auxiliary. Only the vocabulary head scores the main task. Teacher forcing is causal. All proofs remain visible, with zero latent slots. The BTR treatment combines explicit binding supervision, a longer trace, and visible access to the bound category. This design cannot isolate those components.

Every run uses 1,000 AdamW updates of 32 prompts, four microbatches of two same-depth quartets, gradient clipping at 1, weight decay 0.01, a 3e−5 peak rate, 50 warmup steps and cosine decay. The BF16 backbone uses autocast. Both tied vocabulary projections and loss reductions run in FP32, with TF32 disabled. No dropout or checkpoint selection. All inference uses FP32. Torch 2.10.0+cu130 warned that the GB10 reports SM 12.1 while it lists support through SM 12.0. Causal masking, projection precision, target partition and early-layer gradient checks passed on device. See binding/validate.log and evidence/yue2.lock.

## Endpoints

The fresh primary test contains 1,000 quartets across 232 graph templates held out by disconnected component length. Only the named subject and the order of facts change within each quartet. The single-prompt score is answer accuracy. A successful name pair requires both answers correct with every premise fixed. The quartet requires both name pairs in both fact orders correct. The same-category control expects invariance under a name switch. The generic flip field in summary.json means both name-pair answers correct even in that control. Matched, depth (5–8 edges), language, and same-category tests contain 500 quartets each. Language changes both wording and vocabulary. Development contains 240 quartets.

Generate the proof greedily from just the question through the Answer delimiter, with at most 32 generated tokens. A missing delimiter is a failure. Choose True when its logit strictly exceeds False. Report invalid outputs, ties, exact proof matches, correct answers with exact traces, first/last fact position effects and whether text is identical under a name swap. Binding is an exact first category including its period. The stop diagnostic checks a well-formed category sequence of the required length with a delimiter. Exact trace is stricter. A separate test supplies the entire verified category trace before scoring the answer. A third supplies only the true or opposite starting category. Neither assisted result enters the free score.

Differences pair the same quartets between arms, average across seeds, then resample structural templates with replacement 10,000 times using seed 1701. Intervals describe variation across templates conditional on these seeds, not between training runs. The post hoc legacy replay uses identical archived name pairs. The exploratory article audit removes isolated indefinite articles from generated category sequences only. It cannot change answers or correct wrong paths. All strict scores remain unchanged.

## Reproduction

On golden-goddess, copy the source files and shell scripts to an empty sibling of the previous astra-matched and astra-deduction run directories under ~/projects/research-only. The old gated checkpoints and the GPT-2 weights are needed for a full reproduction. Run in the new directory.

```bash
set -euo pipefail
p=$HOME/projects/yue2/.venv/bin/python
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4
ln -s ../astra-matched/gpt2.safetensors .
(cd ../astra-deduction && grep gated checkpoints.sha | sha256sum -c -)
cp ../astra-deduction/primary.jsonl prior-primary.jsonl
cp ../astra-deduction/swapped.jsonl prior-swapped.jsonl
"$p" -m unittest
"$p" binding_data.py
"$p" -u intervene.py
bash run_binding.sh
bash evaluate_binding.sh
"$p" binding_score.py
"$p" article_audit.py
"$p" -u replay_names.py
```

Compare manifest.json to binding/manifest.json. GPU arithmetic may vary. To audit the supplied records without any weights, extract the records archive and run binding_score.py, article_audit.py and replay_names.py --score-only from the source tree with the records directory as the working directory. Python and NumPy suffice. Checkpoints remain on golden-goddess at ~/projects/research-only/astra-binding/ARM-SEED/final.safetensors.
