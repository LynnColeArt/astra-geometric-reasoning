"""Check full boundary restoration online without a second prompt or proof pass."""

import csv
import json
import torch
from common import rows, guard
from corpus import encode
from batches import pack
from decoding import project, STOP
from four_eval import global_copy
from four_score import key
from split_eval import load, model_for, SEEDS


@torch.no_grad()
def generate_live(model, traversal, polarity, prompts):
    """Cache block 8 inputs alongside normal KV. Recompute only the verdict query and its KV."""
    base = model.h[8]
    ids, pad, *_ = pack([(encode(p + "\n"), [], 0) for p in prompts], 0)
    n = ids.shape[1]
    t = torch.arange(n + 32, device="cuda")
    pos = (t[None, :] - pad[:, None]).clamp_min(0)
    mask = (t[None, :] >= pad[:, None])[:, None, None, :]
    causal = mask[:, :, :, :n] & (t[:n, None] >= t[None, :n])[None, None]
    history = []

    def capture(module, args):
        history.append(args[0])

    hook = traversal.register_forward_pre_hook(capture)
    model.h[8] = traversal
    try:
        h, kv = model.run(model.wte(ids) + model.wpe(pos[:, :n]), causal, None)
        done = torch.zeros(len(ids), dtype=torch.bool, device="cuda")
        margins = torch.zeros_like(done, dtype=torch.float32)
        emitted = []
        for i in range(n, n + 32):
            out = project(h[:, -1], model).argmax(-1)
            emitted.append(out)
            valid = mask[:, :, :, : i + 1]
            past = kv
            h, kv = model.run(model.wte(out[:, None]) + model.wpe(pos[:, i : i + 1]), valid, past)
            new = (out == STOP) & ~done
            if new.any():
                x = torch.cat(history, 1)[new]
                ln = base.ln_1(x)
                q, k, v = (
                    base.attn.c_attn(ln)
                    .view(len(x), i + 1, 3, 12, 64)
                    .permute(2, 0, 3, 1, 4)
                    .unbind()
                )
                later = [tuple(z[new] for z in pair) for pair in past[9:]]
                cache = (x[:, -1:], ln, q[:, :, -1:], k, v, valid[new], later)
                model.h[8] = base
                scores = polarity(model, cache)
                model.h[8] = traversal
                margins[new] = scores[:, 1] - scores[:, 0]
                done |= new
                if done.all():
                    break
    finally:
        hook.remove()
        model.h[8] = base
    for tokens, gap in zip(torch.stack(emitted, 1).tolist(), margins.tolist(), strict=True):
        yield (tokens[: tokens.index(STOP)], gap) if STOP in tokens else (tokens, None)


def verify(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    traversal = global_copy(model, load(name, "traversal"))
    p = load(name, "polarity")
    data = list(rows("adapt-test.jsonl"))
    with open(name + "-isolate.csv") as f:
        ref = {key(r): r for r in csv.DictReader(f) if r["mode"] == "free"}
    errors = []
    for i in range(0, len(data), 128):
        guard()
        batch = data[i : i + 128]
        for r, (ids, z) in zip(
            batch, generate_live(model, traversal, p, [x["prompt"] for x in batch]), strict=True
        ):
            target = ref[key(r)]
            assert ids == json.loads(target["ids"])
            if z is None:
                assert not target["retain_QKVO"]
            else:
                expected = float(target["retain_QKVO"])
                assert (z > 0) == (expected > 0)
                errors.append(abs(z - expected))
    print(name, len(data), "proofs", len(errors), "verdicts", max(errors), flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        verify(seed)
