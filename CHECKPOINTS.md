# Trained checkpoints

The [v1.0.0 release](https://github.com/LynnColeArt/astra-geometric-reasoning/releases/tag/v1.0.0) distributes 24 GPT-2 124M fine-tunes as separate safetensors files. Each file contains model parameters for the architecture in [reasoner.py](reasoner.py). The [GPT-2 license](notices/GPT-2-LICENSE) accompanies the weights. The base initialization is pinned in [MATCHED.md](MATCHED.md).

| Stage | Arms | SHA-256 manifest |
|---|---|---|
| matched | A, D, E, F | [12 files](matched/checkpoints.sha) |
| deduction | fixed, gated | [6 files](deduction/checkpoints.sha) |
| binding | BTR, TR | [6 files](binding/checkpoints.sha) |

Use a fresh destination. This example downloads the binding study from the repository root. Change the stage variable to retrieve another group. The three BTR files are the fine-tunes used for the final head interventions.

```bash
set -eu
stage=binding
dest=$(mktemp -d)/astra-$stage
while read -r digest path; do
  run=${path%/*}
  mkdir -p "$dest/$run"
  gh release download v1.0.0 --repo LynnColeArt/astra-geometric-reasoning \
    --pattern "$run.safetensors" --output "$dest/$path"
done < "$stage/checkpoints.sha"
(cd "$dest" && sha256sum -c -) < "$stage/checkpoints.sha"
echo "$dest"
```

For the late-stage GPU experiments, place astra-binding next to the run directory. The smaller adapters and gates live in Git. The [final input manifest](headroles/inputs.sha) records their hashes alongside those of the referenced inputs.
