# Astra · Geometric reasoning in GPT-2 124M

Can a small transformer follow the right chain of rules when two chains lead to opposite answers? Astra follows that question from a frozen benchmark replay through matched training, proof generation and causal interventions on individual attention heads.

**Start with the [frozen test](FINDINGS.md), [matched training results](matched/RESULTS.md) or [final circuit study](headroles/RESULTS.md).** The experiments ran on an NVIDIA GB10. You can reproduce the final tables and figure on CPU from this checkout.

## What changed as the tests got harder

* The released Phase 4b model reproduced all 3,000 archived pairs. It answered True on all 4,000 independent primary prompts, completing zero of 1,000 counterfactual quartets. The [test design](FROZEN.md) explains the distribution change.
* The proposed geometric penalty missed the matched study’s transfer threshold. Later experiments separated choosing a subject, traversing implications, deciding when to stop and reading signed evidence.
* On 3,072 withheld-grammar trials, exact proof plus correct verdict rose from 56.41% to 95.28% when hand-coded stopping and polarity rules replaced both learned decisions. The rules knew the withheld syntax. This measures a ceiling under the frozen traversal policy.
* On verified property-first proofs, changing “forbidden” to “required” slightly lowered the True score. The largest individual negative effects came from values read at the final proof period by heads 0 and 8 in blocks 6 and 7. The [joint interventions](headroles/RESULTS.md) locate a route for that response. They leave the model’s much larger preference for False unexplained.

![Causal effects of exchanging keys, values and output contributions in blocks 6 and 7](headroles/headroles.png)

## Reproduce the final analysis

Use Python 3.11 or 3.12 with NumPy and Matplotlib. Keep assertions enabled. From the repository root run

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy matplotlib
export OPENBLAS_NUM_THREADS=1
python headroles_score.py
python headroles_plot.py
```

Compare [all 1,404 contrasts](headroles/effects.csv) and the [54 joint follow-ups](headroles/joint.csv). The [methods](headroles/METHODS.md) define the token partitions, controls, graph resampling and simultaneous bands. Regenerating GPU traces requires the model weights and additional dependencies below.

## Study guide

Read each result alongside its own methods and controls. Datasets, proof formats and denominators changed across stages. Several follow-ups use hypotheses selected on the same graphs.

| Stage | Experiments in order |
|---|---|
| Frozen baselines | [Replay and independent quartets](FINDINGS.md) · [Methods](FROZEN.md) · [Scorecard](evidence/scorecard.md) |
| Matched training | [A, D, E and F](matched/RESULTS.md) · [Protocol](MATCHED.md) |
| Proof supervision | [Verified deductions](deduction/RESULTS.md) · [Protocol](DEDUCTION.md) · [Subject binding](binding/RESULTS.md) · [Protocol](BINDING.md) |
| Circuit interventions | [Looking Glass](glass/RESULTS.md) · [Binding and traversal](substitution/RESULTS.md) · [Terminal rules](terminal/RESULTS.md) |
| Signed evidence | [Residual and language head](signed/RESULTS.md) · [Attention paths](paths/RESULTS.md) |
| Four-head adapters | [Answer only](adapter/RESULTS.md) · [Full pass](fullpass/RESULTS.md) · [Separate objectives](split/RESULTS.md) |
| Attention isolation | [Projection restoration](isolation/RESULTS.md) · [Token roles](roles/RESULTS.md) |
| Proof boundaries | [Residual probes](boundary/RESULTS.md) · [Matched tokens](tokens/RESULTS.md) · [Dual markers](dual/RESULTS.md) |
| Stopping and polarity | [Stopping policies](stop/RESULTS.md) · [Factorial substitutions](factorial/RESULTS.md) |
| Causal localization | [Independent signs](routing/RESULTS.md) · [Residual decomposition](residual/RESULTS.md) · [Heads and roles](headroles/RESULTS.md) |

## Data and checkpoints

* [Four record archives](records/) cover the initial replay, matched training, deduction and binding. Verify with `(cd records && sha256sum -c SHA256SUMS)`. Extract each into a separate directory. The matched archive includes its own astra-matched directory. Regenerate the two omitted upstream prompt inputs using the [replay instructions](FROZEN.md#reconstruct-the-replay-inputs).
* Later stages include raw measurements, selected adapters, gate weights, analysis scripts and figures in the stage directories. [Trained GPT-2 checkpoints](https://github.com/LynnColeArt/astra-geometric-reasoning/releases/tag/v1.0.0) are separate release assets. See [checkpoint instructions](CHECKPOINTS.md).
* The original GPU protocols record machine-specific paths and environment inventories. Adapt paths on other machines. See the [GPU replay instructions](GPU.md) for the public dependency and checkpoint setup. The external Looking Glass installation used by [lg_adapter.py](lg_adapter.py) is hash-pinned and is not bundled. The final CPU analysis uses saved measurements and needs neither Looking Glass nor the checkpoints.
* The benchmark splits are now exposed. Use new held-out instances and structures for confirmatory work.

## Attribution

This is an independent evaluation of Julian D. Michels and Sophontic Inc.'s [Geometric Reasoner 124M and MiniBench](https://github.com/SophonticAI/Geometric-Reasoner-124M/tree/df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60). See the [recorded revision and hardware](evidence/release.txt) and [upstream notices](notices/sophontic/). Obtain the original Arena data and Phase 4b weights upstream. The control model was [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). The fine-tuned models and their predictions were produced using [GPT-2](https://huggingface.co/openai-community/gpt2) under its [Modified MIT terms](notices/GPT-2-LICENSE). Third-party notices apply to their respective materials.
