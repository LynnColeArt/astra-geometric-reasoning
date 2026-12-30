"""Looking Glass on verified generated prefixes and the isolated Answer computation."""

import csv
import numpy as np
import torch
from boundary_trace import fit, layout
from corpus import answers
from lg_adapter import Surface, Trace
from dual_eval import SEEDS, model_for, load, global_copy, read, guard, rows, key, fingerprint


def capture_batch(model, original, a, batch):
    seqs, marks = zip(*(layout(r) for r in batch))
    b, n = len(batch), max(map(len, seqs))
    ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs], device="cuda")
    t = torch.arange(n, device="cuda")
    pos = t[None, :] - torch.tensor([n - len(s) for s in seqs], device="cuda")[:, None]
    valid = (pos >= 0)[:, None, None, :]
    mask = valid & (t[:, None] >= t[None, :])[None, None]
    dots = torch.tensor(
        [[j in m for j in range(len(s) - n, len(s))] for s, m in zip(seqs, marks)], device="cuda"
    )
    assert dots[:, -2].all()
    x = model.wte(ids) + model.wpe(pos.clamp_min(0)) + dots[:, :, None] * a.d
    x[:, -2] += a.t - a.d
    net = Surface(model)
    parts = []
    inputs = []

    def record(module, args, out):
        parts.append(out[0][:, -2:].clone())
        if module is model.h[7]:
            inputs.append(out[0])

    with Trace(net, mask) as tr:
        for block in model.h:
            tr.handles.append(block.register_forward_hook(record))
        net((x, mask, None))
    assert len(tr.errors) == len(parts) == 12
    error = torch.stack(tr.errors).max().item()
    assert error < 0.001
    # Recompute the final query using the deployed isolated adapter.
    # The causal prefix is unchanged. Replace only the last four Answer states.
    h = torch.stack(parts, 1)
    # Capture full block 7 output via the hook above.
    pre = inputs[0]
    ln = model.h[8].ln_1(pre)
    q = model.h[8].attn.c_attn(ln[:, -1:]).view(b, 1, 3, 12, 64)[:, :, 0].transpose(1, 2)
    k, v = net.cache[8]
    base = original.attn.c_attn(ln).view(b, n, 3, 12, 64)[:, :, 1].transpose(1, 2)
    k = torch.where(dots[:, None, :, None], base, k)
    later = [tuple(u[:, :, :-1] for u in kv) for kv in net.cache[9:]]
    adapted = []

    def save(module, args):
        adapted.append(args[0].reshape(b, 768).clone())

    hooks = [layer.register_forward_pre_hook(save) for layer in [*model.h[9:], model.ln_f]]
    try:
        z = a.p(model, (pre[:, -1:], ln, q, k, v, valid, later))
    finally:
        for hook in hooks:
            hook.remove()
    h[:, 8:, 1] = torch.stack(adapted, 1)
    lens = torch.nn.functional.linear(model.ln_f(h), model.wte.weight[answers])
    assert torch.allclose(z, lens[:, -1, 1], atol=0.0002)
    return h, lens[..., 1] - lens[..., 0], error


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    a, _ = read(name, "isolated")
    with open(name + "-factorial.csv") as f:
        gaps = {
            key(r): float(r["gap"])
            for r in csv.DictReader(f)
            if r["stop"] == "oracle" and int(r["exact"])
        }
    train = list(rows("adapt-train.jsonl"))
    test = [r for r in rows("adapt-test.jsonl") if key(r) in gaps]
    assert len(gaps) == len(test)
    data = train + test
    parts = []
    for i in range(0, len(data), 64):
        guard()
        parts.append(capture_batch(model, original, a, data[i : i + 64]))
        if i % 512 == 0:
            print(name, i)
    x, lens, errors = zip(*parts)
    n = len(train)
    x = torch.cat(x)
    lens = torch.cat(lens)[n:].cpu().numpy()
    expected = np.array([gaps[key(r)] for r in test])
    delta = abs(lens[:, -1, 1] - expected)
    print(
        name,
        "trace",
        max(errors),
        "max delta",
        delta.max(),
        "changes",
        sum((lens[:, -1, 1] > 0) != (expected > 0)),
    )
    assert delta.max() < 0.005
    vocab = {c: i for i, c in enumerate(sorted({r["proof"][-1] for r in train}))}
    cat = torch.tensor([vocab.get(r["proof"][-1], -1) for r in data], device="cuda")
    sign = torch.tensor([2 * r["gold"] - 1 for r in train], device="cuda")
    shuffled = sign[torch.randperm(n, generator=torch.Generator().manual_seed(seed))]
    y = torch.cat(
        [sign[:, None], shuffled[:, None], torch.nn.functional.one_hot(cat[:n], len(vocab))], 1
    )
    scores = []
    for state in x.flatten(1, 2).unbind(1):
        mu, w = fit(state[:n], y)
        pred = (state[n:] - mu) @ w
        hit = pred[:, 2:].argmax(1) == cat[n:]
        scores.append(torch.cat([pred[:, :2], hit[:, None]], 1))
    scores = torch.stack(scores, 1).reshape(len(test), 12, 2, 3).cpu().numpy()
    np.savez_compressed(
        name + "-residual.npz", keys=np.array([key(r) for r in test]), lens=lens, scores=scores
    )
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
