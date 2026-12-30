"""Autonomous decoding with direct and preview gates, plus matched key interventions."""

import csv
import json
import time
import torch
from safetensors.torch import load_file
from batches import pack
from decoding import STOP, project
from common import rows, guard
from four_adapter import proof
from token_train import cache_batch
from corpus import encode
from four_score import key
from dual_train import ARMS, Dual, DOT, features, SEEDS, model_for, load, global_copy, fingerprint

KINDS = ("direct", "preview")
MASKS = ("none", "deduction", "terminal", "both")


def read(name, arm):
    a = Dual()
    a.load_state_dict(load_file(f"{name}-{arm}-dual.safetensors"))
    gates = {}
    for kind in KINDS:
        g = torch.nn.Linear(768, 1)
        g.load_state_dict(load_file(f"{name}-{arm}-{kind}.safetensors"))
        gates[kind] = g.cuda().eval()
    return a.cuda().eval(), gates


@torch.no_grad()
def propose(model, a, gates, prompts, limit=32):
    """Simulate both policies on their common continuation. Stop each at its first positive."""
    ids, pad, *_ = pack([(encode(p + "\n"), [], 0) for p in prompts], 0)
    b, n = ids.shape
    t = torch.arange(n + limit, device="cuda")
    pos = (t[None, :] - pad[:, None]).clamp_min(0)
    mask = (t[None, :] >= pad[:, None])[:, None, None, :]
    causal = mask[:, :, :, :n] & (t[:n, None] >= t[None, :n])[None, None]
    state = []

    def capture(module, args, out):
        state[:] = [features(out[0][:, -1])]

    hook = model.h[-1].register_forward_hook(capture)
    try:
        h, kv = model.run(model.wte(ids) + model.wpe(pos[:, :n]), causal, None)
        end = torch.full((b, 2), -1, device="cuda", dtype=torch.long)
        emitted = []
        decisions = []
        for i in range(limit):
            logits = project(h[:, -1], model)
            # Only a trained gate can stop. No fallback to the old Answer prediction.
            logits[:, STOP] = -torch.inf
            token = logits.argmax(1)
            emitted.append(token)
            dot = token == DOT
            direct = gates["direct"](state[0])[:, 0]
            j = n + i
            x = model.wte(token) + dot[:, None] * a.d + model.wpe(pos[:, j])
            h, kv = model.run(x[:, None], mask[:, :, :, : j + 1], kv)
            preview = gates["preview"](state[0])[:, 0]
            values = torch.stack((direct, preview), 1)
            decisions.append(values)
            end = torch.where((end < 0) & dot[:, None] & (values > 0), i, end)
            if (end >= 0).all():
                break
    finally:
        hook.remove()
    result = {k: [] for k in KINDS}
    for path, z, ends in zip(
        torch.stack(emitted, 1).tolist(),
        torch.stack(decisions, 1).tolist(),
        end.tolist(),
        strict=True,
    ):
        for j, kind in enumerate(KINDS):
            ids = path[: ends[j] + 1] if ends[j] >= 0 else path
            result[kind].append(
                (ids, ends[j] >= 0, [z[k][j] for k, v in enumerate(ids) if v == DOT])
            )
    return result


def score(model, original, a, batch, paths, valid, masks):
    out = {m: [None] * len(batch) for m in masks}
    if valid:
        cache = cache_batch(model, [batch[j] for j in valid], [paths[j] for j in valid], True)
        for m in masks:
            z = a(model, original, cache, m)
            assert torch.isfinite(z).all()
            for j, gap in zip(valid, (z[:, 1] - z[:, 0]).tolist(), strict=True):
                out[m][j] = gap
    return out


@torch.no_grad()
def test(seed):
    start = time.monotonic()
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    data = list(rows("adapt-test.jsonl"))
    with open(name + "-isolate.csv") as f:
        previous = {key(r): json.loads(r["ids"]) for r in csv.DictReader(f) if r["mode"] == "free"}
    with open(name + "-dual.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "graph grammar flip subject gold arm mode valid exact ids direct preview none deduction terminal both".split()
        )
        for arm in ARMS:
            a, gates = read(name, arm)
            for i in range(0, len(data), 128):
                guard()
                batch = data[i : i + 128]
                generated = propose(model, a, gates, [r["prompt"] for r in batch])
                for mode in ("given", "matched", *KINDS):
                    decisions = {k: [[] for r in batch] for k in KINDS}
                    if mode in KINDS:
                        paths, ok, decisions[mode] = zip(*generated[mode])
                    else:
                        paths = [proof(r) if mode == "given" else previous[key(r)] for r in batch]
                        ok = [True] * len(paths)
                    if mode == "given":
                        cache = cache_batch(model, batch, paths, True)
                        pre, post, y, bi = a(model, original, cache, gates=True)
                        for k, states in zip(KINDS, (pre, post)):
                            for j, v in zip(
                                bi.tolist(), gates[k](states)[:, 0].tolist(), strict=True
                            ):
                                decisions[k][j].append(v)
                        del cache
                    valid = [j for j, v in enumerate(ok) if v]
                    margins = score(model, original, a, batch, paths, valid, MASKS)
                    for j, r in enumerate(batch):
                        exact = ok[j] and paths[j] == proof(r)
                        w.writerow(
                            [
                                *key(r),
                                r["gold"],
                                arm,
                                mode,
                                int(ok[j]),
                                int(exact),
                                paths[j],
                                *[decisions[k][j] for k in KINDS],
                                *[margins[m][j] for m in MASKS],
                            ]
                        )
                f.flush()
                print(name, arm, i + len(batch), round(time.monotonic() - start, 1), flush=True)
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        test(seed)
