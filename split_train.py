"""Separate optimization of rule following and terminal sign, plus a matched joint control."""

import csv
import random
import time
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from corpus import encode
from common import guard, rows
from four_adapter import Adapter
from four_train import fingerprint
from full_train import cache_inputs, forward, logits
from lg_adapter import model_for, SEEDS


def batches(model, split):
    data = list(rows("adapt-" + split + ".jsonl"))
    random.Random(1701).shuffle(data)
    result = []
    for i in range(0, len(data), 64):
        part = data[i : i + 64]
        cache = cache_inputs(model, part)
        bi, slot, target = cache[3:]
        # No loss on binding, including the period after the first category.
        counts = torch.bincount(bi)
        offset = torch.arange(len(bi), device="cuda") - (counts.cumsum(0) - counts)[bi]
        roots = torch.tensor([len(encode(" " + r["proof"][0] + ".")) for r in part], device="cuda")
        keep = offset >= roots[bi]
        assert keep.sum().item() == sum(
            len(encode(" " + ". ".join(r["proof"][1:]) + ".")) + 1 for r in part
        )
        result.append((*cache[:3], bi[keep], slot[keep], target[keep]))
    return result


def loss(model, a, cache, mode):
    h = forward(model, a, cache)
    y, bi, slot, targets = cache[2:]
    tok = F.cross_entropy(F.linear(h[bi, slot], model.wte.weight), targets, reduction="sum")
    if mode == "traversal":
        return tok / len(targets), tok, len(targets)
    return tok / len(targets) + F.cross_entropy(logits(model, h), y), tok, len(targets)


@torch.no_grad()
def validate(model, a, dev, mode):
    total = 0
    count = 0
    for cache in dev:
        if mode == "traversal":
            _, s, n = loss(model, a, cache, mode)
        else:
            n = len(cache[2])
            s = F.cross_entropy(logits(model, forward(model, a, cache)), cache[2], reduction="sum")
        total += s
        count += n
    return (total / count).item()


def fit(model, train, dev, mode, name):
    # Same rank-one initializer and shuffle as the prior experiment.
    torch.manual_seed(1701)
    a = Adapter("wide" if mode == "joint" else "both").cuda()
    opt = torch.optim.AdamW(a.parameters(), lr=0.003, weight_decay=0.01)
    rng = random.Random(1701)
    best = float("inf")
    start = time.monotonic()
    with open(name + "-" + mode + "-curve.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch", "train_loss", "dev_loss", "best"])
        for epoch in range(13):
            guard()
            train_loss = 0.0
            if epoch:
                for cache in rng.sample(train, len(train)):
                    opt.zero_grad(set_to_none=True)
                    objective, _, _ = loss(model, a, cache, mode)
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                    train_loss += objective.detach()
            value = validate(model, a, dev, mode)
            w.writerow([epoch, float(train_loss) / len(train), value, int(value < best)])
            f.flush()
            if value < best:
                best = value
                save_file(a.state_dict(), name + "-" + mode + ".safetensors")
            print(
                name, mode, epoch, round(value, 6), round(time.monotonic() - start, 1), flush=True
            )


def train(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    trainset = batches(model, "train")
    dev = batches(model, "dev")
    for mode in ("traversal", "joint"):
        fit(model, trainset, dev, mode, name)
        assert before == fingerprint(model) and all(p.grad is None for p in model.parameters())
        print(name, mode, "frozen", before, flush=True)
    del trainset, dev
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for seed in SEEDS:
        train(seed)
