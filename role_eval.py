"""Restore only traversal's block 8 keys at annotated positions for the Answer query."""

import csv
import json
import re
import time
import torch
from adapter_data import FORMS
from common import guard, rows
from corpus import encode
from four_adapter import DELIMITER, prepare, prompt
from four_eval import global_copy
from four_score import key
from four_train import fingerprint
from split_eval import model_for, load, SEEDS

ROLES = ("facts", "rules", "positive", "negative", "question", "newline", "proof", "answer")
GROUPS = {r: (r,) for r in ROLES}
GROUPS.update(
    terminals=("positive", "negative"),
    boundary=("question", "newline", "answer"),
    context=ROLES[:4],
    suffix=ROLES[4:],
)
NAMES = ["none", "all", *GROUPS, *["except_" + r for r in GROUPS], *["random_" + r for r in GROUPS]]


def annotate(r, ids):
    parts = r["prompt"].split(". ")
    prop = parts[-1].split()[-1][:-1]
    tokens = []
    labels = []

    def add(s, role):
        t = encode(s)
        labels.extend([ROLES.index(role)] * len(t))
        tokens.extend(t)

    seen = []
    for i, line in enumerate(parts[:-1]):
        if i >= len(parts) - 3:
            assert re.fullmatch(r"\w+ is a \w+", line)
            role = "facts"
        else:
            role = "rules"
            for sign, form in zip(("positive", "negative"), FORMS[r["grammar"]]):
                if re.fullmatch(form.format(c=r"\w+", p=prop), line):
                    role = sign
                    seen.append(role)
            if role == "rules":
                assert re.fullmatch(r"All \w+ are \w+", line)
        add((" " if i else "") + line + ".", role)
    assert sorted(seen) == ["negative", "positive"]
    add(" " + parts[-1], "question")
    add("\n", "newline")
    assert tokens == prompt(r)
    return tokens + ids + DELIMITER, labels + [6] * len(ids) + [7] * len(DELIMITER)


def evaluate(model, original, p, batch):
    seqs, labels = zip(*batch)
    cache, _ = prepare(model, seqs)
    ln = cache[1]
    b, n, _ = ln.shape
    base = original.attn.c_attn(ln).view(b, n, 3, 12, 64)[:, :, 1].transpose(1, 2)
    tag = torch.tensor([[-1] * (n - len(t)) + t for t in labels], device="cuda")
    valid = tag >= 0
    assert torch.equal(valid, cache[5][:, 0, 0])
    masks = {
        s: torch.isin(tag, torch.tensor([ROLES.index(t) for t in group], device="cuda"))
        for s, group in GROUPS.items()
    }
    ranks = torch.rand((b, n), device="cuda").masked_fill(~valid, 2).argsort(1).argsort(1)
    all_masks = [
        valid & False,
        valid,
        *masks.values(),
        *(valid & ~v for v in masks.values()),
        *(ranks < v.sum(1, keepdim=True) for v in masks.values()),
    ]
    results = []
    for m in all_masks:
        current = list(cache)
        current[3] = torch.where(m[:, None, :, None], base, cache[3])
        z = p(model, current)
        results.append(z[:, 1] - z[:, 0])
    gaps = torch.stack(results, 1)
    assert torch.isfinite(gaps).all()
    return gaps.tolist()


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    p = load(name, "polarity")
    data = {key(r): r for r in rows("adapt-test.jsonl")}
    with open(name + "-isolate.csv") as f:
        prior = list(csv.DictReader(f))
    torch.manual_seed(1701)
    start = time.monotonic()
    with open(name + "-roles.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["graph", "grammar", "flip", "subject", "mode", "gold", "trace", "tags", *NAMES])
        for i in range(0, len(prior), 128):
            guard()
            chunk = prior[i : i + 128]
            pairs = [annotate(data[key(r)], json.loads(r["ids"])) for r in chunk]
            outputs = evaluate(model, original, p, pairs)
            for r, (_, tags), z in zip(chunk, pairs, outputs, strict=True):
                assert r["retain_-"] and r["retain_K"]
                w.writerow([*key(r), r["mode"], r["gold"], r["trace"], "".join(map(str, tags)), *z])
            f.flush()
            print(name, i + len(chunk), round(time.monotonic() - start, 1), flush=True)
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
