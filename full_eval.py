"""Matched autoregressive evaluation of local and all-position deployments."""

import csv
import time
import torch
from safetensors.torch import load_file
from common import guard, rows
from decoding import generate
from corpus import enc
from four_adapter import Adapter, proof, sequence, DELIMITER, prompt
from four_eval import evaluate_cache, global_copy
from full_train import cache_inputs, forward, logits
from four_train import fingerprint
from lg_adapter import model_for, SEEDS


@torch.no_grad()
def test(seed):
    start = time.monotonic()
    name = f"BTR-{seed}"
    data = list(rows("adapt-test.jsonl"))
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    adapters = {}
    for label in ("both", "full", "proof"):
        a = Adapter("both").cuda().eval()
        a.load_state_dict(load_file(f"{name}-{label}.safetensors"))
        adapters[label] = a
    blocks = {label: global_copy(model, a) for label, a in adapters.items() if label != "both"}
    checked = dict.fromkeys(adapters, 0)
    max_delta = 0
    with open(name + "-fullpass.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["graph", "grammar", "subject", "flip", "gold", "mode", "arm", "trace", "gap", "text"]
        )
        for i in range(0, len(data), 128):
            guard()
            part = data[i : i + 128]
            queries = [r["prompt"] for r in part]
            native = list(generate(model, queries, 0, 32, mixed=False))
            given = evaluate_cache(model, [sequence(r) for r in part], adapters, checked)
            free = {k: v.copy() for k, v in given.items()}
            diff = [
                j for j, (ids, g) in enumerate(native) if g is not None and ids != proof(part[j])
            ]
            if diff:
                other = evaluate_cache(
                    model,
                    [prompt(part[j]) + native[j][0] + DELIMITER for j in diff],
                    adapters,
                    checked,
                )
                for lab, values in other.items():
                    for j, gap in zip(diff, values, strict=True):
                        free[lab][j] = gap

            def record(j, arm, given_gap, ids, gap):
                r = part[j]
                key = [r[k] for k in ("graph", "grammar", "subject", "flip", "gold")]
                exact = int(ids == proof(r) and gap is not None)
                w.writerow(key + ["given", arm, 1, given_gap, ""])
                w.writerow(key + ["free", arm, exact, gap, enc.decode(ids)])

            for j, (ids, g) in enumerate(native):
                if g is not None:
                    assert (free["native"][j] > 0) == (g > 0)
                for lab in given:
                    arm = lab if lab in ("native", "both") else lab + "_local"
                    record(j, arm, given[lab][j], ids, free[lab][j] if g is not None else None)
            cache = cache_inputs(model, part)
            for label, block in blocks.items():
                z = logits(model, forward(model, adapters[label], cache))
                folded = logits(model, forward(model, adapters[label], cache, block))
                max_delta = max(max_delta, (z - folded).abs().max().item())
                torch.testing.assert_close(z, folded, atol=0.002, rtol=0.0001)
                assert torch.equal(z.argmax(1), folded.argmax(1))
                try:
                    model.h[8] = block
                    outputs = list(generate(model, queries, 0, 32, mixed=False))
                finally:
                    model.h[8] = original
                for j, (ids, gap) in enumerate(outputs):
                    record(j, label, (folded[j, 1] - folded[j, 0]).item(), ids, gap)
            f.flush()
            print(name, i + len(part), round(time.monotonic() - start, 1), flush=True)
    assert fingerprint(model) == before
    print(name, "frozen", before, "max logit delta", max_delta, "local", checked, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        test(seed)
