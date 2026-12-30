# Astra frozen reasoning experiment

This repository covers the release replay, the independent falsification test and a post hoc MiniBench control. It contains no weights. The inference scripts run on golden-goddess in two pre-existing Python environments. Exact environment inventories, the pinned release, hashes and measurements are in evidence/. Both runs used native Linux processes without a container. No existing GPU service was stopped.

## Reproduce

Use a clean directory for each run. Do not use Python's -O option because the scripts use assertions. The release must be checked out at the recorded revision under ~/projects/third-party-tools/Geometric-Reasoner-124M. Qwen needs its cached c202236235762e1c871ad0ccb60c8ee5ba337b9a snapshot. Check sha256sum -c evidence/qwen.sha on the host before scoring. Run the following from the unpacked source tree.

```bash
python3 -m unittest
run=$(mktemp -d "$HOME/projects/research-only/astra.XXXXXXXX")
cp *.py *.sh "$run"
cd "$run"
bash reproduce.sh
```

For scoring only, copy the Python sources into the directory containing the unpacked JSONL records and run the following. The first command needs the release checkout. The other commands need NumPy and local records.

```bash
python3 score.py archive
python3 score.py phase.jsonl fixed.jsonl controls.jsonl qwen.jsonl > scores.txt
python3 report.py
python3 diagnostic.py c1-out.jsonl
```

The CPU generator seeds each split with the string 1701 followed by a hyphen and its split name. Bootstrap seed is 1701. The test and its results are now public to this experiment. Future training should use new sealed instances and structures for confirmation.

## Reconstruct the replay inputs

The public records archive keeps our measurements and independent datasets. To regenerate the MiniBench requests and C1 inputs locally, extract records/astra-records.tar.gz into an empty directory, copy the Python sources there, and run the following in that directory before archive scoring. Use Sophontic’s Geometric Reasoner checkout at df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60.

```bash
run=$PWD
root=$HOME/projects/third-party-tools/Geometric-Reasoner-124M
(cd "$root" && python3 demo/evaluation/make_requests.py --model-id sophontic-geometric-reasoning-124m --output "$run/requests.jsonl")
python3 diagnostic.py > c1.jsonl
```

## What the tests measure

The four members of each group are the original, subject edit, distractor edit and both edits. A flip counts only if both sides are correct. Invariant pairs must also be correct on both sides. Each member is an independent request. The answer alternates with the queried fact, while the polarity terms, rules and query stay fixed. Each group contains a pair with identical bags of words and opposite answers. This makes a perfect quartet impossible for a deterministic bag classifier.

A template encodes depth, branching index on each signed chain, shared suffix length and disconnected chain length. Positive and negative chains have equal depth. A side branch from each joins the same distractor suffix. The primary split reserves suffix lengths 2 and 3, while training, matched and language use 0 and 1. This holds out specific topologies within one graph family. It does not test arbitrary DAGs. The 232 primary templates are unequally frequent. Template bootstrap resampling preserves all members and weights the resulting groups equally. A zero-width empirical interval at a boundary does not imply certainty outside the observed templates.

The language split changes vocabulary and phrasing together. The depth split uses depths 5 through 8. The bag and query controls use multinomial naive Bayes fitted on 8,000 separately seeded groups. The symbolic oracle uses typed edges, a topological forward pass, independent backward reachability, proof witnesses and a round trip over the two controlled grammars. It assumes this grammar. The release shortcut takes the first property match and compares its polarity to the query, excluding the comparative family.

## Model paths and limitations

Phase 4b uses the released tokenizer and argmax over the full vocabulary. CUDA uses the original chain and projects only the answer hidden state through the output layer. Across 24 reference prompts the largest absolute CPU versus GPU logit discrepancy was 0.000150, below the 0.005 absolute tolerance, with identical argmax. Torch 2.10 warned about SM 12.1 support. A CUDA matrix multiply and backward pass succeeded. The fixed control passes an empty update index to the chain and keeps all four initial latent token embeddings. It tests inference-time dependence on reinjection. It cannot determine what training learned from feedback.

Qwen uses BF16, SDPA, native chat formatting with thinking off, greedy decoding capped at 16 tokens and exact trimmed answers. True and False are single tokens at the verified boundary. Their log probability difference equals the raw logit difference. Positive margins select True. Binary scoring breaks ties toward False, while generation selected True on primary ties. Margins have the sign True minus False. Raw text, token counts, prompt hashes and batched timings are stored. The two modes share the same forward pass.

Batch-one timing uses 32 warmed short prompts at the front of each sorted run. Treat these as short-input diagnostics. End-to-end batch measurements exclude startup, include response logging, and use different batch sizes. GPU peak allocations and system availability overlap and should never be added. An aborted initial Phase run and an aborted asynchronous Qwen load generated swap writes. Final runs used bounded allocations, synchronous Qwen loading and a guard on additional swap writes. No power or energy comparison was made.

The post hoc C1 diagnostic adds a disconnected category named zavik to all 500 archived C1 pairs. The added premise has opposite polarity to the real property statement. The neutral version uses striped and the competing version uses the target property. Within each side only this property differs. First and last refer to placement before the rule block or just before the final subject fact. The added polarity can change between sides. The independent quartets hold the entire rule block fixed.

No training, cross-checkpoint causal attribution, operator extraction or deployment claim is part of this frozen scorecard. The comparison cannot identify a training loss. Any follow-up should include a simple answer-only arm, matched latent arms with and without the proposed penalty, and shuffled partners. Measure within-label rank and reachability probes to detect collapse.
