"""Factorial test of independently trained traversal and sign adapters."""

import csv
import time
import torch
from safetensors.torch import load_file
from lg_adapter import model_for, SEEDS
from common import guard, rows
from four_adapter import Adapter, DELIMITER, prompt, sequence, proof
from four_eval import global_copy, evaluate_cache
from four_train import fingerprint
from decoding import generate
from corpus import enc


def load(name, mode):
    a = Adapter("wide" if mode == "joint" else "both").cuda().eval()
    a.load_state_dict(load_file(f"{name}-{mode}.safetensors"))
    return a


def score(model, data, generated, polarity, checks):
    adapters = {"polarity": polarity} if polarity is not None else {}
    given = evaluate_cache(model, [sequence(r) for r in data], adapters, checks)
    free = {k: v.copy() for k, v in given.items()}
    changed = [i for i, (ids, g) in enumerate(generated) if g is not None and ids != proof(data[i])]
    if changed:
        seq = [prompt(data[i]) + generated[i][0] + DELIMITER for i in changed]
        alt = evaluate_cache(model, seq, adapters, checks)
        for k, values in alt.items():
            for i, v in zip(changed, values, strict=True):
                free[k][i] = v
    for i, (_, g) in enumerate(generated):
        if g is None:
            for k in free:
                free[k][i] = None
        else:
            assert (free["native"][i] > 0) == (g > 0)
    return given, free


@torch.no_grad()
def test(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    traversal = global_copy(model, load(name, "traversal"))
    joint = global_copy(model, load(name, "joint"))
    polarity = load(name, "polarity")
    checks = dict(polarity=0)
    data = list(rows("adapt-test.jsonl"))
    start = time.monotonic()
    with open(name + "-split.csv", "x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("graph grammar subject flip gold mode arm trace gap text".split())
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]

            def record(label, given, free, out):
                for r, z, g, (ids, _) in zip(batch, given, free, out, strict=True):
                    key = [r[k] for k in ("graph", "grammar", "subject", "flip", "gold")]
                    exact = int(g is not None and ids == proof(r))
                    writer.writerow(key + ["given", label, 1, z, ""])
                    writer.writerow(key + ["free", label, exact, g, enc.decode(ids)])

            try:
                for block, label, local in [
                    (original, "native", "polarity"),
                    (traversal, "traversal", "combined"),
                    (joint, "joint", None),
                ]:
                    model.h[8] = block
                    out = list(generate(model, [r["prompt"] for r in batch], 0, 32, mixed=False))
                    given, free = score(model, batch, out, polarity if local else None, checks)
                    record(label, given["native"], free["native"], out)
                    if label == "native":
                        clean_given = given["polarity"]
                    if local:
                        record(local, given["polarity"], free["polarity"], out)
                    if label == "traversal":
                        traversal_trace = out
            finally:
                model.h[8] = original
            # A second pass reads the same generated proof without traversal's cache.
            valid_indices = [j for j, (_, gap) in enumerate(traversal_trace) if gap is not None]
            seq = [prompt(batch[j]) + traversal_trace[j][0] + DELIMITER for j in valid_indices]
            handoff = [None] * len(batch)
            if seq:
                z = evaluate_cache(model, seq, {"polarity": polarity}, checks)["polarity"]
                for j, v in zip(valid_indices, z, strict=True):
                    handoff[j] = v
            record("handoff", clean_given, handoff, traversal_trace)
            f.flush()
            print(name, i + len(batch), round(time.monotonic() - start, 1), flush=True)
    assert before == fingerprint(model)
    print(name, "frozen", before, "fold", checks, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        test(seed)
