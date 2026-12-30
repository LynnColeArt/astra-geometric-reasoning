"""Generate common no-stop trajectories and cache pre-boundary features."""

import time
import torch
from safetensors.torch import save_file
from dual_eval import (
    read,
    pack,
    encode,
    features,
    project,
    DOT,
    STOP,
    guard,
    rows,
    model_for,
    load,
    SEEDS,
    global_copy,
    fingerprint,
)


@torch.no_grad()
def rollout(model, a, gate, prompts, limit=32):
    ids, pad, *_ = pack([(encode(p + "\n"), [], 0) for p in prompts], 0)
    _, n = ids.shape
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
        states = []
        emitted = []
        gaps = []
        for i in range(limit):
            logits = project(h[:, -1], model)
            logits[:, STOP] = -torch.inf
            token = logits.argmax(1)
            states.append(state[0])
            gaps.append(gate(state[0])[:, 0])
            emitted.append(token)
            j = n + i
            x = model.wte(token) + (token == DOT)[:, None] * a.d + model.wpe(pos[:, j])
            h, kv = model.run(x[:, None], mask[:, :, :, : j + 1], kv)
    finally:
        hook.remove()
    ids = torch.stack(emitted, 1)
    dots = ids == DOT
    return dict(
        ids=ids.cpu(),
        features=torch.stack(states, 1)[dots].cpu(),
        learned=torch.stack(gaps, 1)[dots].cpu(),
    )


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    start = time.monotonic()
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    a, g = read(name, "isolated")
    for split in ("train", "dev", "test"):
        data = list(rows("adapt-" + split + ".jsonl"))
        parts = []
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]
            parts.append(rollout(model, a, g["direct"], [r["prompt"] for r in batch]))
            print(name, split, i + len(batch), round(time.monotonic() - start, 1), flush=True)
        cache = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        assert torch.isfinite(cache["features"]).all()
        save_file(cache, f"{name}-{split}-roll.safetensors")
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
