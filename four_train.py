"""Train on familiar grammar only and select epochs on a separate familiar dev set."""

import csv
import random
import time
import hashlib
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from lg_adapter import model_for, SEEDS
from common import guard, rows
from four_adapter import Adapter, ARMS, prepare, sequence


def fingerprint(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def batches(model, split):
    data = list(rows("adapt-" + split + ".jsonl"))
    random.Random(1701).shuffle(data)
    out = []
    for i in range(0, len(data), 64):
        guard()
        part = data[i : i + 64]
        cache, base = prepare(model, [sequence(r) for r in part])
        y = torch.tensor([r["gold"] for r in part], device="cuda")
        out.append((cache, base, y))
    return out


@torch.no_grad()
def validate(adapter, model, dev):
    z = torch.cat([adapter(model, b[0]) for b in dev])
    y = torch.cat([b[2] for b in dev])
    return F.cross_entropy(z, y).item(), (z.argmax(1) == y).float().mean().item()


def train(seed):
    name = "BTR-" + str(seed)
    start = time.monotonic()
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    train = batches(model, "train")
    dev = batches(model, "dev")
    print(name, "cache", time.monotonic() - start, torch.cuda.memory_allocated() / 1e9, flush=True)
    with open(name + "-curve.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "epoch", "train_loss", "dev_loss", "dev_acc", "best"])
        for arm in ARMS:
            torch.manual_seed(1701)
            adapter = Adapter(arm).cuda()
            opt = torch.optim.AdamW(adapter.parameters(), lr=0.003, weight_decay=0.01)
            rng = random.Random(1701)
            best = float("inf")
            for epoch in range(13):
                guard()
                loss_sum = 0.0
                if epoch:
                    for cache, base, y in rng.sample(train, len(train)):
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(adapter(model, cache), y)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            adapter.parameters(), 1.0, error_if_nonfinite=True
                        )
                        opt.step()
                        loss_sum += loss.detach()
                else:
                    with torch.no_grad():
                        z = adapter(model, dev[0][0])
                        torch.testing.assert_close(z, dev[0][1], atol=0.001, rtol=1e-4)
                loss, acc = validate(adapter, model, dev)
                w.writerow([arm, epoch, float(loss_sum) / len(train), loss, acc, int(loss < best)])
                if loss < best:
                    best = loss
                    selected = epoch
                    save_file(adapter.state_dict(), name + "-" + arm + ".safetensors")
            f.flush()
            print(
                name, arm, selected, round(best, 4), round(time.monotonic() - start, 1), flush=True
            )
    assert before == fingerprint(model) and all(p.grad is None for p in model.parameters())
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        train(seed)
