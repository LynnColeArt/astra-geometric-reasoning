"""Matched readouts over the same proposed proof. Only the interface and polarity learn."""

import csv
import random
import time
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file
from common import guard, rows
from four_adapter import Adapter, prompt, proof, DELIMITER
from four_eval import global_copy
from four_train import fingerprint
from split_eval import load, model_for, SEEDS

ARMS = ("period", "answer", "terminal", "continuous", "deduction")
DOT = 13


class Interface(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.p = Adapter("both")
        if arm != "period":
            self.offset = nn.Parameter(torch.zeros(768))

    def embed(self, model, ids, state):
        x = model.wte(ids)
        if self.arm == "period":
            return x
        if self.arm == "continuous":
            # Pass the preceding last-block residual, normalized to embedding scale.
            v = F.layer_norm(state, (768,)) * model.wte.weight[DOT].std() + self.offset
            return torch.cat((v[:, None], x[:, 1:]), 1)
        mask = ids == (DELIMITER[0] if self.arm == "answer" else DOT)
        return x + mask[:, :, None] * self.offset

    def forward(self, model, cache):
        past, norm, state, ids, positions, valid, causal, _ = cache
        x = self.embed(model, ids, state) + model.wpe(positions)
        later = []
        for i, block in enumerate(model.h):
            if i == 8:
                final = x[:, -1:]
                ln = torch.cat((norm, block.ln_1(x)), 1)
                q = (
                    block.attn.c_attn(ln[:, -1:])
                    .view(len(ids), 1, 3, 12, 64)[:, :, 0]
                    .transpose(1, 2)
                )
            x, kv = block(x, causal, past[i])
            if i == 8:
                k, v = kv
            if i > 8:
                later.append(tuple(a[:, :, :-1] for a in kv))
        return self.p(model, (final, ln, q, k, v, valid, later))


@torch.no_grad()
def cache_batch(model, data, paths, early):
    prefixes = []
    tails = []
    for r, path in zip(data, paths, strict=True):
        assert path[-1] == DOT
        idx = path.index(DOT) if early else len(path) - 1
        prefixes.append(prompt(r) + path[:idx])
        tails.append(path[idx:] + DELIMITER)

    def packed(seq):
        width = max(map(len, seq))
        ids = torch.tensor([[0] * (width - len(s)) + s for s in seq], device="cuda")
        lengths = torch.tensor([len(s) for s in seq], device="cuda")
        pos = torch.arange(width, device="cuda")[None, :] + lengths[:, None] - width
        return ids, pos, lengths

    ids, pos, lengths = packed(prefixes)
    mask = (pos >= 0)[:, None, None, :]
    t = torch.arange(ids.size(1), device="cuda")
    causal = mask & (t[:, None] >= t[None, :])[None, None]
    x = model.wte(ids) + model.wpe(pos.clamp_min(0))
    past = []
    for i, block in enumerate(model.h):
        if i == 8:
            norm = block.ln_1(x)
        x, kv = block(x, causal, None)
        past.append(tuple(t.contiguous() for t in kv))
    state = x[:, -1].clone()
    ids, pos, _ = packed(tails)
    valid = torch.cat((mask, (pos >= 0)[:, None, None, :]), 3)
    t = torch.arange(valid.size(-1), device="cuda")
    causal = valid & (t[-ids.size(1) :, None] >= t[None, :])[None, None]
    y = torch.tensor([r["gold"] for r in data], device="cuda") if "gold" in data[0] else None
    return past, norm, state, ids, (pos + lengths[:, None]).clamp_min(0), valid, causal, y


def batches(model, split, early):
    data = list(rows("adapt-" + split + ".jsonl"))
    random.Random(1701).shuffle(data)
    out = []
    for i in range(0, len(data), 64):
        guard()
        batch = data[i : i + 64]
        out.append(cache_batch(model, batch, [proof(r) for r in batch], early))
    return out


@torch.no_grad()
def validate(model, a, dev):
    z = torch.cat([a(model, b) for b in dev])
    y = torch.cat([b[-1] for b in dev])
    return F.cross_entropy(z, y).item(), (z.argmax(1) == y).float().mean().item(), z


def fit(model, name, arm, train, dev, w):
    torch.manual_seed(1701)
    a = Interface(arm).cuda()
    opt = torch.optim.AdamW(a.parameters(), lr=0.003, weight_decay=0.01)
    rng = random.Random(1701)
    best = float("inf")
    for epoch in range(13):
        guard()
        total = 0.0
        if epoch:
            for b in rng.sample(train, len(train)):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(a(model, b), b[-1])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                total += loss.detach()
        value, acc, z = validate(model, a, dev)
        if not epoch:
            initial = z
        w.writerow([arm, epoch, float(total) / len(train), value, acc, int(value < best)])
        if value < best:
            best = value
            chosen = epoch
            save_file(a.state_dict(), name + "-" + arm + "-token.safetensors")
        if epoch % 4 == 0:
            print(name, arm, epoch, value, flush=True)
    print(name, arm, "selected", chosen, best, flush=True)
    return initial


def train(seed):
    name = f"BTR-{seed}"
    start = time.monotonic()
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    torch.cuda.set_per_process_memory_fraction(0.19)
    with torch.no_grad():
        model.h[8] = global_copy(model, load(name, "traversal"))
    with open(name + "-tokens-curve.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("arm epoch train_loss dev_loss dev_accuracy best".split())
        for early in (False, True):
            trainset = batches(model, "train", early)
            dev = batches(model, "dev", early)
            print(
                name,
                "cache",
                torch.cuda.memory_allocated() / 1e9,
                time.monotonic() - start,
                flush=True,
            )
            for arm in ARMS:
                if (arm == "deduction") != early:
                    continue
                z = fit(model, name, arm, trainset, dev, w)
                if arm == "period":
                    ref = z
                elif arm != "continuous":
                    torch.testing.assert_close(z, ref, atol=0.002, rtol=0.0001)
                f.flush()
                print(name, arm, "seconds", round(time.monotonic() - start, 1), flush=True)
            del dev, trainset
            torch.cuda.empty_cache()
    model.h[8] = original
    assert before == fingerprint(model) and all(p.grad is None for p in model.parameters())
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        train(seed)
