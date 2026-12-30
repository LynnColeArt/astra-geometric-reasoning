"""Two learned boundary embeddings, selective verdict keys and prefix-only gates."""

import csv
import time
import random
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from token_train import (
    DOT,
    batches,
    Adapter,
    load,
    model_for,
    SEEDS,
    guard,
    global_copy,
    fingerprint,
)

ARMS = ("shared", "isolated")


def features(x):
    return F.layer_norm(x, (768,))


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = Adapter("both")
        self.d = nn.Parameter(torch.zeros(768))
        self.t = nn.Parameter(torch.zeros(768))

    def forward(self, model, original, cache, mask="both", gates=False):
        past, norm, state, ids, positions, valid, causal, _ = cache
        dots = ids == DOT
        last = dots & (torch.arange(ids.size(1), device="cuda") == ids.size(1) - 2)
        earlier = dots & ~last
        x = model.wte(ids) + model.wpe(positions) + dots[:, :, None] * self.d
        if not gates:
            x = x + last[:, :, None] * (self.t - self.d)
        later = []
        for i, block in enumerate(model.h):
            if not gates and i == 8:
                final = x[:, -1:]
                tail = block.ln_1(x)
                ln = torch.cat((norm, tail), 1)
                q = (
                    block.attn.c_attn(tail[:, -1:])
                    .view(len(ids), 1, 3, 12, 64)[:, :, 0]
                    .transpose(1, 2)
                )
            x, kv = block(x, causal, past[i])
            if gates:
                continue
            if i == 8:
                k, v = kv
                if mask != "none":
                    restore = {"both": dots, "deduction": earlier, "terminal": last}[mask]
                    base = (
                        original.attn.c_attn(tail)
                        .view(len(ids), -1, 3, 12, 64)[:, :, 1]
                        .transpose(1, 2)
                    )
                    keys = torch.where(restore[:, None, :, None], base, k[:, :, -ids.size(1) :])
                    k = torch.cat((past[i][0], keys), 2)
            if i > 8:
                later.append(tuple(a[:, :, :-1] for a in kv))
        if gates:
            bi, pos = dots.nonzero(as_tuple=True)
            # The first category ends in the cached prefix, before any padded tail.
            prev = torch.where(
                (pos == dots.long().argmax(1)[bi])[:, None], state[bi], x[bi, pos - 1]
            )
            return features(prev), features(x[bi, pos]), last[bi, pos].float(), bi
        return self.p(model, (final, ln, q, k, v, valid, later))


def fit(name, arm, model, original, train, dev, w):
    torch.manual_seed(1701)
    a = Dual().cuda()
    opt = torch.optim.AdamW(a.parameters(), lr=0.003, weight_decay=0.01)
    rng = random.Random(1701)
    best = float("inf")
    path = f"{name}-{arm}-dual.safetensors"
    mask = "both" if arm == "isolated" else "none"
    for epoch in range(13):
        guard()
        if epoch:
            for b in rng.sample(train, len(train)):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(a(model, original, b, mask), b[-1])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            z = torch.cat([a(model, original, b, mask) for b in dev])
            y = torch.cat([b[-1] for b in dev])
            value = F.cross_entropy(z, y).item()
            acc = (z.argmax(1) == y).float().mean().item()
            w.writerow([arm, "verdict", epoch, value, acc, int(value < best)])
            if value < best:
                best = value
                save_file(a.state_dict(), path)
            if epoch % 4 == 0:
                print(name, arm, epoch, value, flush=True)
    a.load_state_dict(load_file(path))
    with torch.no_grad():

        def extract(data):
            parts = [a(model, original, b, gates=True) for b in data]
            return [torch.cat(x) for x in list(zip(*parts))[:3]]

        tr = extract(train)
        dv = extract(dev)
    # Each decision is trained on a prefix without a terminal cue or Answer logit.
    for idx, kind in enumerate(("direct", "preview")):
        gate = nn.Linear(768, 1, device="cuda")
        nn.init.zeros_(gate.weight)
        nn.init.zeros_(gate.bias)
        opt = torch.optim.AdamW(gate.parameters(), lr=0.003, weight_decay=0.01)
        best = float("inf")
        rng = torch.Generator().manual_seed(1701)
        for epoch in range(13):
            if epoch:
                for ix in torch.randperm(len(tr[2]), generator=rng).split(128):
                    opt.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(gate(tr[idx][ix])[:, 0], tr[2][ix])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
            with torch.no_grad():
                z = gate(dv[idx])[:, 0]
                value = F.binary_cross_entropy_with_logits(z, dv[2]).item()
                acc = ((z > 0) == dv[2].bool()).float().mean().item()
                w.writerow([arm, kind, epoch, value, acc, int(value < best)])
                if value < best:
                    best = value
                    save_file(gate.state_dict(), f"{name}-{arm}-{kind}.safetensors")
        print(name, arm, kind, best, flush=True)


def train(seed):
    name = f"BTR-{seed}"
    start = time.monotonic()
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    torch.cuda.set_per_process_memory_fraction(0.19)
    with torch.no_grad():
        model.h[8] = global_copy(model, load(name, "traversal"))
    tr = batches(model, "train", True)
    dv = batches(model, "dev", True)
    print(name, "cache", time.monotonic() - start, flush=True)
    with open(name + "-dual-curve.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("arm task epoch loss accuracy best".split())
        for arm in ARMS:
            fit(name, arm, model, original, tr, dv, w)
            f.flush()
            print(name, arm, "seconds", round(time.monotonic() - start, 1), flush=True)
    assert all(p.grad is None for p in model.parameters())
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        train(seed)
