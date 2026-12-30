"""Unsigned graph validation, trajectory fitting and stopping policy comparison."""

import argparse
import csv
import json
import re
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from adapter_data import FORMS
from corpus import enc
from dual_eval import (
    read,
    model_for,
    global_copy,
    load,
    score,
    rows,
    DOT,
    STOP,
    fingerprint,
    SEEDS,
    guard,
    key,
)

POLICIES = ("learned", "oracle", "trajectory", "hybrid")


def graph(prompt):
    # Do not pass a grammar tag, reference proof, sign or answer to the verifier.
    parts = prompt.split(". ")
    who, prop = re.fullmatch(r"True or false: (\w+) is (\w+)\?", parts.pop()).groups()
    facts = {}
    edges = set()
    ends = set()
    for line in parts:
        m = re.fullmatch(r"(\w+) is a (\w+)", line)
        if m:
            facts[m[1]] = m[2]
            continue
        for pair in FORMS.values():
            terminal = next(
                (
                    match
                    for form in pair
                    if (match := re.fullmatch(form.format(c=r"(\w+)", p=prop), line))
                ),
                None,
            )
            if terminal:
                ends.add(terminal[1])
                break
        else:
            edges.add(re.fullmatch(r"All (\w+) are (\w+)", line).groups())
    assert len(ends) == 2 and len(facts) == 2
    reachable = ends.copy()
    while True:
        more = {u for u, v in edges if v in reachable} - reachable
        if not more:
            break
        reachable.update(more)
    return facts[who], edges, ends, reachable


def annotate(prompt, ids):
    root, edges, ends, reachable = graph(prompt)
    state = []
    prev = None
    alive = True
    start = 0
    for i, token in enumerate(ids):
        if token != DOT:
            continue
        text = enc.decode(ids[start:i])
        word = text[1:]
        alive = (
            alive
            and text == " " + word
            and (word == root if prev is None else (prev, word) in edges)
        )
        alive = alive and word in reachable
        state.append("end" if alive and word in ends else "continue" if alive else "dead")
        prev = word
        start = i + 1
    return state


def dataset(name, split):
    cache = load_file(f"{name}-{split}-roll.safetensors")
    data = list(rows("adapt-" + split + ".jsonl"))
    paths = cache["ids"].tolist()
    assert len(data) == len(paths) and all(STOP not in p for p in paths)
    states = [annotate(r["prompt"], p) for r, p in zip(data, paths, strict=True)]
    labels = torch.tensor([s == "end" for seq in states for s in seq], dtype=torch.float32)
    assert len(labels) == len(cache["features"]) == len(cache["learned"])
    print(name, split, len(data), len(labels), int(labels.sum()), flush=True)
    return data, paths, states, cache, labels


def fit(name, trim):
    # Same optimizer, input, stop threshold and model capacity as the old direct gate.
    train = dataset(name, "train")
    dev = dataset(name, "dev")
    x, y = train[3]["features"].cuda(), train[-1].cuda()
    u, v = dev[3]["features"].cuda(), dev[-1].cuda()
    if trim:
        keep = torch.tensor(
            [("end" not in seq[:i]) for seq in train[2] for i in range(len(seq))], device="cuda"
        )
        x, y = x[keep], y[keep]
        if trim == "prefix":
            keep_dev = torch.tensor(
                [("end" not in seq[:i]) for seq in dev[2] for i in range(len(seq))], device="cuda"
            )
            u, v = u[keep_dev], v[keep_dev]
        print(name, "trimmed", len(y), int(y.sum()), flush=True)
    output = name + "-" + trim if trim else name
    gate = torch.nn.Linear(768, 1, device="cuda")
    torch.nn.init.zeros_(gate.weight)
    torch.nn.init.zeros_(gate.bias)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.003, weight_decay=0.01)
    rng = torch.Generator().manual_seed(1701)
    best = float("inf")
    path = output + "-trajectory.safetensors"
    with Path(output + "-stop-curve.csv").open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch", "loss", "accuracy", "best"])
        for epoch in range(13):
            if epoch:
                for ix in torch.randperm(len(y), generator=rng).split(128):
                    opt.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(gate(x[ix])[:, 0], y[ix])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
            with torch.no_grad():
                z = gate(u)[:, 0]
                value = F.binary_cross_entropy_with_logits(z, v).item()
                w.writerow(
                    [epoch, value, ((z > 0) == v.bool()).float().mean().item(), int(value < best)]
                )
                if value < best:
                    best = value
                    save_file(gate.state_dict(), path)
    gate.load_state_dict(load_file(path))
    return gate


def choose(ids, states, old, new):
    stops = {}
    for pos, state, o, t in zip(
        [i + 1 for i, x in enumerate(ids) if x == DOT], states, old, new, strict=True
    ):
        rules = (o > 0, state == "end", t > 0, state == "end" or (state == "dead" and t > 0))
        for policy, stop in zip(POLICIES, rules):
            if stop:
                stops.setdefault(policy, pos)
    return stops


@torch.no_grad()
def evaluate(name, gate, trim):
    data, paths, states, cache, _ = dataset(name, "test")
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    a, _ = read(name, "isolated")
    old = cache["learned"].tolist()
    new = gate(cache["features"].cuda())[:, 0].tolist()
    cursor = 0
    output = name + "-" + trim if trim else name
    with open(output + "-stop.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "graph",
                "grammar",
                "flip",
                "subject",
                "gold",
                "ids",
                "states",
                "old",
                "new",
                *[k + s for k in POLICIES for s in ("_stop", "_gap")],
            ]
        )
        for i in range(0, len(data), 128):
            guard()
            pending = []
            jobs = {}
            for j in range(i, i + 128):
                r = data[j]
                end = cursor + len(states[j])
                z, t = old[cursor:end], new[cursor:end]
                cursor = end
                stops = choose(paths[j], states[j], z, t)
                for cut in stops.values():
                    jobs.setdefault((j, cut), len(jobs))
                pending.append(
                    (j, [*key(r), r["gold"], paths[j], json.dumps(states[j]), z, t], stops)
                )
            margins = []
            keys = list(jobs)
            for off in range(0, len(keys), 128):
                batch = keys[off : off + 128]
                margins += score(
                    model,
                    original,
                    a,
                    [dict(prompt=data[j]["prompt"]) for j, c in batch],
                    [paths[j][:c] for j, c in batch],
                    list(range(len(batch))),
                    ["both"],
                )["both"]
            for j, record, stops in pending:
                for policy in POLICIES:
                    cut = stops.get(policy)
                    record.extend([cut, margins[jobs[j, cut]] if cut else None])
                w.writerow(record)
            f.flush()
            print(name, "evaluated", i + 128, flush=True)
    model.h[8] = original
    assert fingerprint(model) == before and cursor == len(old)
    print(name, "frozen", before, flush=True)


def run(seed, trim=""):
    name = f"BTR-{seed}"
    gate = fit(name, trim)
    evaluate(name, gate, trim)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--trim", choices=["trim", "prefix"], default="")
    args = cli.parse_args()
    for seed in SEEDS:
        run(seed, args.trim)
