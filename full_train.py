"""All-position block 8 adaptation. Only layers upstream of block 8 are cached."""

import csv
import random
import time
import sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from common import guard, rows
from corpus import answers
from four_adapter import Adapter, sequence, proof
from four_train import fingerprint
from lg_adapter import model_for, SEEDS


@torch.no_grad()
def cache_inputs(model, data):
    seqs = [sequence(r) for r in data]
    n = max(map(len, seqs))
    ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs], device="cuda")
    pad = torch.tensor([n - len(s) for s in seqs], device="cuda")
    t = torch.arange(n, device="cuda")
    positions = (t[None, :] - pad[:, None]).clamp_min(0)
    mask = (t[None, :] >= pad[:, None])[:, None, None, :] & (t[:, None] >= t[None, :])[None, None]
    x = model.wte(ids) + model.wpe(positions)
    for block in model.h[:8]:
        x, _ = block(x, mask, None)
    label = torch.tensor([r["gold"] for r in data], device="cuda")
    # Positions immediately before each gold category token and Answer delimiter.
    indices = [(j, k) for j, r in enumerate(data) for k in range(n - len(proof(r)) - 2, n - 1)]
    batch, slot = torch.tensor(indices, device="cuda").T
    return x, mask, label, batch, slot, ids[batch, slot + 1]


def batches(model, split):
    data = list(rows("adapt-" + split + ".jsonl"))
    random.Random(1701).shuffle(data)
    return [cache_inputs(model, data[i : i + 64]) for i in range(0, len(data), 64)]


def forward(model, adapter, cache, merged=None):
    x, mask = cache[:2]
    if merged is None:
        b, t, _ = x.shape
        layer = model.h[8]
        norm = layer.ln_1(x)
        orig = layer.attn.c_attn(norm).view(b, t, 3, 12, 64)
        delta = torch.stack([adapter.ops[k](norm) for k in "QKV"], 2).view(b, t, 3, 4, 64)
        heads = torch.tensor(adapter.heads, device=x.device)
        q, k, v = orig.index_add(3, heads, delta).permute(2, 0, 3, 1, 4).unbind()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)
        selected = out.index_select(2, heads).reshape(b, t, 256)
        x = x + layer.attn.c_proj(out.reshape(b, t, 768)) + adapter.ops["O"](selected)
        x = x + layer.mlp.c_proj(F.gelu(layer.mlp.c_fc(layer.ln_2(x)), approximate="tanh"))
    else:
        x, _ = merged(x, mask, None)
    for block in model.h[9:]:
        x, _ = block(x, mask, None)
    return model.ln_f(x)


def logits(model, x):
    return F.linear(x[:, -1], model.wte.weight[answers])


@torch.no_grad()
def validate(model, adapter, dev):
    z = torch.cat([logits(model, forward(model, adapter, b)) for b in dev])
    y = torch.cat([b[2] for b in dev])
    return F.cross_entropy(z, y).item(), (z.argmax(1) == y).float().mean().item()


def train(seed, objectives):
    start = time.monotonic()
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    trainset = batches(model, "train")
    dev = batches(model, "dev")
    for objective in objectives:
        assert objective in ("full", "proof")
        torch.manual_seed(1701)
        adapter = Adapter("both").cuda()
        rng = random.Random(1701)
        opt = torch.optim.AdamW(adapter.parameters(), lr=0.003, weight_decay=0.01)
        best = float("inf")
        tag = name + "-" + objective
        with open(tag + "-curve.csv", "w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["epoch", "verdict_loss", "proof_loss", "dev_loss", "dev_acc", "best"])
            for epoch in range(13):
                guard()
                total = torch.zeros(2, device="cuda")
                if epoch:
                    for cache in rng.sample(trainset, len(trainset)):
                        opt.zero_grad(set_to_none=True)
                        h = forward(model, adapter, cache)
                        y, bi, slot, targets = cache[2:]
                        verdict = F.cross_entropy(logits(model, h), y)
                        token = h.new_zeros(())
                        if objective == "proof":
                            token = F.cross_entropy(
                                F.linear(h[bi, slot], model.wte.weight), targets
                            )
                        (verdict + token).backward()
                        torch.nn.utils.clip_grad_norm_(
                            adapter.parameters(), 1.0, error_if_nonfinite=True
                        )
                        opt.step()
                        total += torch.stack([verdict, token]).detach()
                else:
                    with torch.no_grad():
                        torch.testing.assert_close(
                            forward(model, adapter, dev[0]),
                            forward(model, adapter, dev[0], model.h[8]),
                            atol=0.0005,
                            rtol=0.0001,
                        )
                loss, acc = validate(model, adapter, dev)
                w.writerow([epoch, *(total / len(trainset)).tolist(), loss, acc, int(loss < best)])
                f.flush()
                if loss < best:
                    best = loss
                    selected = epoch
                    save_file(adapter.state_dict(), tag + ".safetensors")
                print(
                    tag,
                    epoch,
                    round(loss, 4),
                    round(acc, 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert before == fingerprint(model) and all(p.grad is None for p in model.parameters())
        print(tag, "frozen", before, selected, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        train(seed, sys.argv[1:] or ["full", "proof"])
