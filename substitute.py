"""Replace attention routing at a category boundary without writing logits or tokens."""

import csv
import json
import sys
import random
import time
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from lg_adapter import ROOT, guard, model_for, rows
from corpus import encode, enc, answers
from batches import DELIMITER
from puzzles import parse

(STOP,) = DELIMITER
(DOT,) = encode(".")
PANELS = json.loads(Path("panels.json").read_text())


def compile_routes(prompt):
    """Two independent chains. Ignore terminal signs and prune shared distractors."""
    edges, facts, subject, _ = parse(prompt, int("Every " in prompt))
    ids = encode(prompt + "\n")
    incoming = Counter(b for a, b, k in edges if not k)
    successor = {}
    for a, b, k in edges:
        if not k and incoming[b] == 1:
            assert a not in successor
            successor[a] = b

    def span(word, kind):
        intro = encode(" is a" if kind == "B" or "Every " in prompt else " are")
        part = encode(" " + word)
        seq = intro + part + [DOT]
        (start,) = [j + len(intro) for j in range(len(ids)) if ids[j : j + len(seq)] == seq]
        return tuple(range(start - len(ids), start + len(part) - len(ids)))

    (other,) = [x for x in facts if x != subject]
    a, b = facts[subject], facts[other]
    start = (span(a, "B"), span(b, "B"))
    walk = {}
    while a in successor and b in successor:
        x, y = successor[a], successor[b]
        pair = (span(x, "T"), span(y, "T"))
        walk[tuple(encode(" " + a))] = pair
        walk[tuple(encode(" " + b))] = pair[::-1]
        a, b = x, y
    assert a not in successor and b not in successor
    return ids, start, walk


@contextmanager
def redirect(model, cache, width, routes, task, mode, dev):
    """Use cached V at fixed prompt addresses. Keep all nonselected outputs intact."""
    if mode in ("native", "block") or not any(routes):
        yield
        return
    family = "bind" if task == "B" else "walk"
    groups = (family, "shared")
    selected = defaultdict(list)
    for group in groups:
        for layer, h in PANELS[group + ("_control0" if mode == "random" else "")]:
            selected[layer].append(h)
    active = [i for i, r in enumerate(routes) if r]
    # The counterfactual router diverts the first transition only.
    spans = [routes[i][int(mode == "foil")] for i in active]
    n = len(spans)
    if not dev:
        mode_address = torch.tensor([width + s[0] for s in spans], device="cuda")
    indices = torch.tensor(active, device="cuda")
    if dev:
        weights = torch.zeros((n, width - 1))
        for j, s in enumerate(spans):
            use = s[:1] if mode == "first" else s[-1:] if mode == "last" else s
            weights[j, [width + k for k in use]] = 1 / len(use)
        weights = weights.cuda()
    handles = []
    try:
        for layer, heads in selected.items():
            values = cache[layer][1]
            h = torch.tensor(heads, device="cuda")
            # Only source positions from the original prompt are accessible.
            if dev:
                v = values[indices[:, None], h, : width - 1]
                replacement = torch.einsum("bn,bhnd->bhd", weights, v)
            else:
                replacement = values[indices[:, None], h, mode_address[:, None]]
            if mode == "zero":
                replacement.zero_()

            def replace(module, args, h=h, replacement=replacement):
                z = args[0].clone()
                assert z.shape[1] == 1
                z.view(-1, 12, 64)[indices[:, None], h] = replacement
                return (z,)

            handles.append(model.h[layer].attn.c_proj.register_forward_pre_hook(replace))
        yield
    finally:
        for handle in handles:
            handle.remove()


def prepare(model, circuits):
    width = max(len(ids) for ids, _, _ in circuits)
    pad = torch.tensor([width - len(ids) for ids, _, _ in circuits], device="cuda")
    ids = torch.tensor([[0] * (width - len(ids)) + ids for ids, _, _ in circuits], device="cuda")
    t = torch.arange(width, device="cuda")
    pos = (t[None, :] - pad[:, None]).clamp_min(0)
    valid = (t[None, :] >= pad[:, None])[:, None, None, :]
    mask = valid & (t[:, None] >= t[None, :])[None, None]
    x = model.wte(ids) + model.wpe(pos)
    _, past = model.run(x[:, :-1], mask[:, :, :-1, :-1], None)
    return width, x[:, -1:], valid, pos[:, -1:], past


def decode(model, circuits, prepared, task, mode, dev, observe=None):
    width, x, mask, pos, past = prepared
    emitted = [[] for _ in circuits]
    result = [None] * len(circuits)
    calls = [0] * len(circuits)
    routes = [r[1] if task == "B" else None for r in circuits]
    for step in range(33):
        allowed = mask
        if mode not in ("native", "open") and any(routes):
            blocked = [(j, width + k) for j, r in enumerate(routes) if r for s in r for k in s]
            a, b = torch.tensor(blocked, device="cuda").T
            allowed = mask.clone()
            allowed[a, 0, 0, b] = False
        if observe is not None:
            active = [
                j for j, ids in enumerate(emitted) if result[j] is None and ids and ids[-1] == STOP
            ]
            if active:
                observe(active, emitted, width, x, mask, past)
        with redirect(model, past, width, routes, task, mode, dev):
            h, past = model.run(x, allowed, past)
        logits = F.linear(h[:, 0], model.wte.weight)
        token = logits.argmax(-1)
        decisions = (logits[:, answers[1]] > logits[:, answers[0]]).long()
        batch = torch.stack((token, decisions), 1).tolist()
        next_routes = []
        for j, (tok, decision) in enumerate(batch):
            route = None
            if result[j] is None:
                calls[j] += int(routes[j] is not None)
                if emitted[j] and emitted[j][-1] == STOP:
                    result[j] = str(bool(decision))
                elif step < 32:
                    emitted[j].append(tok)
                    if tok == DOT and task == "T":
                        tail = emitted[j][:-1]
                        start = len(tail) - tail[::-1].index(DOT) if DOT in tail else 0
                        route = circuits[j][2].get(tuple(tail[start:]))
            next_routes.append(route)
        if all(result) or step == 32:
            break
        routes = next_routes
        if task == "T" and mode == "foil" and step > 0:
            routes = [r[::-1] if r and calls[j] else r for j, r in enumerate(routes)]
        pos = pos + 1
        mask = F.pad(mask, (0, 1), value=True)
        x = model.wte(token[:, None]) + model.wpe(pos)
    return list(zip(emitted, result, calls))


def measure(data, out, task, dev, arm):
    for i, (ids, pred, calls) in enumerate(out):
        row = data[i]

        def proof(r):
            return encode(" " + ". ".join(r["proof"][int(arm == "TR") : -1]) + ".") + [STOP]

        own, other = proof(row), proof(data[i ^ 1])
        if task == "T" and not dev:
            other = own[: own.index(DOT) + 1] + other[other.index(DOT) + 1 :]
        first = own[: own.index(DOT) + 1]
        yield [
            row["group"],
            row["variant"],
            row["depth"],
            row["template"],
            calls,
            int(ids[: len(first)] == first),
            int(ids == own),
            int(ids == other),
            int(pred == row["gold"]),
            int(pred is None),
            enc.decode(ids),
            pred,
        ]


@torch.inference_mode()
def run(split, limit, seed, options, arm="BTR"):
    name = arm + "-" + seed
    model = model_for(name)
    data = list(rows(ROOT / (split + ".jsonl")))
    dev = split == "dev"
    if dev:
        data = data[: 4 * limit]
    else:
        pick = random.Random(1701).sample(range(len(data) // 4), limit)
        data = [data[4 * i + j] for i in pick for j in range(4)]
    size = 128 if dev else 256
    circuits = [compile_routes(r["prompt"]) for r in data]
    start = time.monotonic()
    with open(f"{name}-{split}.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "task mode group variant depth template calls first trace alternate answer invalid generated pred".split()
        )
        for i in range(0, len(data), size):
            guard()
            batch = circuits[i : i + size]
            prepared = prepare(model, batch)
            for task in "BT":
                for mode in options:
                    if task == "T" and mode == "native":
                        continue
                    out = decode(model, batch, prepared, task, mode, dev)
                    for row in measure(data[i : i + size], out, task, dev, arm):
                        w.writerow([task, mode] + row)
            f.flush()
            print(name, split, i + len(batch), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:])
