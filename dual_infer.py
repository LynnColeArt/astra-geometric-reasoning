"""Autonomous dual-marker inference and full-sequence verification."""

import argparse
import csv
import json
import torch
from common import rows
from corpus import enc
from four_adapter import prepare, prompt, DELIMITER
from four_score import key
from dual_eval import ARMS, MASKS, DOT, read, propose, model_for, load, global_copy, SEEDS
from decoding import STOP


def replay(model, original, a, batch, paths, masks):
    seqs = [prompt(r) + path + DELIMITER for r, path in zip(batch, paths, strict=True)]
    width = max(map(len, seqs))
    tagged = torch.zeros(len(seqs), width, dtype=torch.bool, device="cuda")
    for j, path in enumerate(paths):
        tagged[j, -len(path) - 1 : -1] = torch.tensor(path, device="cuda") == DOT
    final = torch.zeros_like(tagged)
    final[:, -2] = True
    assert tagged[:, -2].all()

    def embed(module, args, out):
        return out + (tagged & ~final)[:, :, None] * a.d + final[:, :, None] * a.t

    hook = model.wte.register_forward_hook(embed)
    try:
        cache, _ = prepare(model, seqs)
    finally:
        hook.remove()
    ln = cache[1]
    base = original.attn.c_attn(ln).view(len(batch), width, 3, 12, 64)[:, :, 1].transpose(1, 2)
    results = {}
    for mask in masks:
        where = {
            "both": tagged,
            "none": tagged & False,
            "deduction": tagged & ~final,
            "terminal": final,
        }[mask]
        current = list(cache)
        current[3] = torch.where(where[:, None, :, None], base, cache[3])
        z = a.p(model, current)
        results[mask] = (z[:, 1] - z[:, 0]).tolist()
    return results


@torch.no_grad()
def infer(seed, arms, prompts, check=False):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    for arm in arms:
        a, gates = read(name, arm)
        for i in range(0, len(prompts), 64):
            batch = prompts[i : i + 64]
            predictions = propose(model, a, gates, batch)
            for kind, result in predictions.items():
                valid = [j for j, (_, ok, _) in enumerate(result) if ok]
                selected = "both" if arm == "isolated" else "none"
                values = (
                    replay(
                        model,
                        original,
                        a,
                        [dict(prompt=batch[j]) for j in valid],
                        [result[j][0] for j in valid],
                        MASKS if check else [selected],
                    )
                    if valid
                    else {}
                )
                for j, (path, ok, logits) in enumerate(result):
                    margins = {m: z[valid.index(j)] for m, z in values.items()} if ok else {}
                    trace = []
                    for k, v in enumerate(path):
                        if v == DOT:
                            trace.append(
                                "<terminal>" if ok and k == len(path) - 1 else "<deduction>"
                            )
                        else:
                            trace.append(enc.decode([v]))
                    yield dict(
                        index=i + j,
                        arm=arm,
                        gate=kind,
                        proof="".join(trace).strip(),
                        ids=path,
                        stop_logits=logits,
                        margins=margins,
                        verdict=margins[selected] > 0 if ok else None,
                    )


def verify(seed):
    assert STOP == 23998
    data = list(rows("adapt-test.jsonl"))[::25]
    with open(f"BTR-{seed}-dual.csv") as f:
        ref = {(key(r), r["arm"], r["mode"]): r for r in csv.DictReader(f)}
    count = 0
    error = 0
    for p in infer(seed, ARMS, [r["prompt"] for r in data], True):
        r = ref[key(data[p["index"]]), p["arm"], p["gate"]]
        assert json.loads(r["ids"]) == p["ids"] and bool(int(r["valid"])) == (
            p["verdict"] is not None
        )
        for m, z in p["margins"].items():
            target = float(r[m])
            assert (z > 0) == (target > 0)
            error = max(error, abs(z - target))
            count += 1
    assert error < 0.003
    print(seed, len(data), "prompts", count, "margins", error, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=1701)
    cli.add_argument("--arm", choices=ARMS, default="isolated")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("prompts", nargs="*")
    args = cli.parse_args()
    if args.check:
        verify(args.seed)
    elif args.prompts:
        for item in infer(args.seed, [args.arm], args.prompts):
            print(json.dumps(item))
    else:
        cli.error("Supply a prompt or --check")
