"""Looking Glass residual readouts of the preceding category and queried sign."""

import argparse
import csv
import json
import time
from four_score import key
from corpus import enc
import numpy as np
import torch
from torch.nn.functional import one_hot
from lg_adapter import Surface, Trace, SEEDS, model_for
from common import guard, rows
from four_eval import global_copy
from four_adapter import prompt, DELIMITER
from corpus import encode
from split_eval import load
from four_train import fingerprint

SEPS = {".": "dot", ";": "semi", ",": "comma", "|": "bar"}


def layout(r, sep="."):
    ids = prompt(r)
    if "generated" in r:
        gen = r["generated"]
        return ids + gen + DELIMITER, [len(ids) + i for i, t in enumerate(gen) if t == 13]
    marks = []
    for word in r["proof"]:
        ids.extend(encode(" " + word))
        marks.append(len(ids))
        ids.extend(encode(sep))
    assert len(encode(sep)) == 1
    return ids + DELIMITER, marks


def trace(model, data, sep):
    vectors = []
    errors = []
    for i in range(0, len(data), 64):
        guard()
        seqs, marks = zip(*(layout(r, sep) for r in data[i : i + 64]))
        n = max(map(len, seqs))
        ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs], device="cuda")
        pad = torch.tensor([n - len(s) for s in seqs], device="cuda")
        bi, idx = zip(*[(j, k) for j, m in enumerate(marks) for k in m])
        b = torch.tensor(bi, device="cuda")
        pos = torch.tensor(idx, device="cuda") + pad[b]
        t = torch.arange(n, device="cuda")
        mask = (t[None, :] >= pad[:, None])[:, None, None, :] & (t[:, None] >= t[None, :])[
            None, None
        ]
        x = model.wte(ids) + model.wpe((t[None, :] - pad[:, None]).clamp_min(0))
        net = Surface(model)
        parts = []

        def capture(module, args, out):
            parts.append(out[0][b, pos])

        with Trace(net, mask) as tr:
            for block in model.h:
                tr.handles.append(block.register_forward_hook(capture))
            net((x, mask, None))
        assert len(tr.errors) == len(parts) == 12
        errors.append(torch.stack(tr.errors).max())
        vectors.append(torch.stack(parts, 1).cpu())
    err = torch.stack(errors).max().item()
    print("trace", sep, len(data), err, flush=True)
    assert err < 0.001
    return torch.cat(vectors)


def labels(data, vocab):
    pairs = [(vocab.get(c, -1), r["gold"]) for r in data for c in r["proof"]]
    return torch.tensor(pairs, device="cuda").T


def fit(x, y):
    # One centered linear ridge fit per block. Scale penalty to mean diagonal.
    x = x.double()
    center = x.mean(0)
    x = x - center
    gram = x.T @ x
    gram.diagonal().add_(gram.diagonal().mean() * 0.1)
    return center, torch.linalg.solve(gram, x.T @ y.double())


@torch.no_grad()
def run(seed, generated=False):
    name = f"BTR-{seed}"
    start = time.monotonic()
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    train = list(rows("adapt-train.jsonl"))
    test = list(rows("adapt-test.jsonl"))
    vocab = {c: i for i, c in enumerate(sorted({w for r in train for w in r["proof"]}))}
    cat, sign = labels(train, vocab)
    y = torch.cat([one_hot(cat, len(vocab)).float(), (2 * sign - 1)[:, None]], 1)
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(1701))
    y = torch.cat([y, y[perm]], 1)
    x = trace(model, train, ".")
    fits = [fit(x[:, i].cuda(), y) for i in range(12)]
    del x
    if generated:
        with open(name + "-isolate.csv") as f:
            ref = {key(r): r for r in csv.DictReader(f) if r["mode"] == "free"}
        for r in test:
            old = ref[key(r)]
            gen = json.loads(old["ids"])
            assert gen[-1] == 13 and encode(".") == [13]
            r["generated"] = gen
            r["proof"] = [s.strip() for s in enc.decode(gen).split(".")[:-1]]
            assert len(r["proof"]) == gen.count(13)
    c, s = labels(test, vocab)
    out = dict(category=c.cpu().numpy(), sign=s.cpu().numpy(), vocab=np.array(list(vocab)))
    for sep, tag in SEPS.items():
        if generated and sep != ".":
            continue
        h = trace(model, test, sep)
        pred = []
        for i, (mu, w) in enumerate(fits):
            scores = (h[:, i].cuda().double() - mu) @ w
            assert torch.isfinite(scores).all()
            pred.append(
                torch.stack(
                    [a for v in scores.chunk(2, 1) for a in (v[:, :-1].argmax(1), v[:, -1])], 1
                )
            )
        out[tag] = torch.stack(pred, 1).cpu().numpy()
        print(name, tag, round(time.monotonic() - start, 1), flush=True)
        del h
    np.savez_compressed(name + ("-generated.npz" if generated else "-boundary.npz"), **out)
    model.h[8] = original
    assert fingerprint(model) == before
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--generated", action="store_true")
    args = cli.parse_args()
    for seed in SEEDS:
        run(seed, args.generated)
