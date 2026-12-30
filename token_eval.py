"""Evaluate frozen proof proposals, and generate online with each-step embedding feedback."""

import csv
import json
import time
import torch
from safetensors.torch import load_file
from token_train import ARMS, DOT, Interface, cache_batch
from split_eval import SEEDS, load, model_for
from common import guard, rows
from four_adapter import DELIMITER, proof, prompt, prepare
from four_eval import global_copy
from four_train import fingerprint
from four_score import key
from decoding import generate


def readouts(name):
    result = {}
    for arm in ARMS:
        a = Interface(arm)
        a.load_state_dict(load_file(f"{name}-{arm}-token.safetensors"))
        result[arm] = a.requires_grad_(False).eval().cuda()
    return result


def feedback(model, marker, prompts):
    # Dot is the interface trigger. Prompt embeddings are never modified.
    def replace(module, args, out):
        ids = args[0]
        if ids.shape[1] == 1:
            return out + (ids == DOT).unsqueeze(-1) * marker.offset
        return out

    hook = model.wte.register_forward_hook(replace)
    try:
        return list(generate(model, prompts, 0, 32, mixed=False))
    finally:
        hook.remove()


def reference(model, a, data, paths, state):
    seqs = [prompt(r) + ids + DELIMITER for r, ids in zip(data, paths, strict=True)]

    def replace(module, args, out):
        if a.arm == "period":
            return out
        if a.arm == "deduction":
            for j, path in enumerate(paths):
                sl = slice(-len(path) - 1, -1)
                out[j, sl] += (args[0][j, sl] == DOT)[:, None] * a.offset
        elif a.arm == "continuous":
            out[:, -2] = (
                torch.nn.functional.layer_norm(state, (768,)) * module.weight[DOT].std() + a.offset
            )
        else:
            out[:, -1 if a.arm == "answer" else -2] += a.offset
        return out

    hook = model.wte.register_forward_hook(replace)
    try:
        cache, _ = prepare(model, seqs)
    finally:
        hook.remove()
    return a.p(model, cache)


def gap(z):
    assert torch.isfinite(z).all()
    return (z[:, 1] - z[:, 0]).tolist()


@torch.no_grad()
def test(seed):
    name = f"BTR-{seed}"
    start = time.monotonic()
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    arms = readouts(name)
    data = list(rows("adapt-test.jsonl"))
    with open(name + "-isolate.csv") as f:
        previous = {key(r): json.loads(r["ids"]) for r in csv.DictReader(f) if r["mode"] == "free"}
    errors = {a: 0 for a in ARMS}
    with open(name + "-tokens.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("graph grammar flip subject gold mode arm exact gap ids".split())
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]
            generated = [previous[key(r)] for r in batch]
            assert all(path[-1] == DOT for path in generated)
            live = feedback(model, arms["deduction"], [r["prompt"] for r in batch])

            def record(arm, mode, values, paths):
                for r, v, path in zip(batch, values, paths, strict=True):
                    w.writerow(
                        [
                            *key(r),
                            r["gold"],
                            mode,
                            arm,
                            int(v is not None and path == proof(r)),
                            v,
                            path,
                        ]
                    )

            for mode, paths in [("given", [proof(r) for r in batch]), ("free", generated)]:
                for early in (False, True):
                    cache = cache_batch(model, batch, paths, early)
                    for arm, a in arms.items():
                        if (arm == "deduction") != early:
                            continue
                        z = a(model, cache)
                        if i == 0:
                            full = reference(model, a, batch, paths, cache[2])
                            errors[arm] = max(errors[arm], (full - z).abs().max().item())
                            torch.testing.assert_close(z, full, atol=0.002, rtol=0.0001)
                            assert torch.equal(full.argmax(1), z.argmax(1))
                        record(arm, mode, gap(z), paths)
                        if arm == "continuous":
                            for intervention, s in [
                                ("offset_only", torch.zeros_like(cache[2])),
                                ("opposite", cache[2][torch.arange(len(batch), device="cuda") ^ 2]),
                            ]:
                                record(
                                    intervention,
                                    mode,
                                    gap(a(model, (*cache[:2], s, *cache[3:]))),
                                    paths,
                                )
            valid = [
                j for j, (ids, g) in enumerate(live) if g is not None and ids and ids[-1] == DOT
            ]
            values = [None] * len(batch)
            if valid:
                cache = cache_batch(
                    model, [batch[j] for j in valid], [live[j][0] for j in valid], True
                )
                for j, v in zip(valid, gap(arms["deduction"](model, cache)), strict=True):
                    values[j] = v
            record("feedback", "free", values, [el[0] for el in live])
            f.flush()
            print(name, i + len(batch), round(time.monotonic() - start, 1), flush=True)
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, "errors", errors, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        test(seed)
