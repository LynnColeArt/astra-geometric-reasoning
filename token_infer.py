"""Greedy proof proposal and boundary scoring without reference tokens or labels."""

import argparse
import csv
import json
import torch
from corpus import enc
from four_score import key
from common import rows
from token_eval import readouts, feedback, generate, gap
from token_train import ARMS, DOT, cache_batch
from split_eval import model_for, global_copy, load, SEEDS


@torch.no_grad()
def infer(seed, prompts):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    model.h[8] = global_copy(model, load(name, "traversal"))
    arms = readouts(name)
    for i in range(0, len(prompts), 64):
        batch = prompts[i : i + 64]
        out = [{} for _ in batch]
        for live in (False, True):
            paths = (
                feedback(model, arms["deduction"], batch)
                if live
                else list(generate(model, batch, 0, 32, mixed=False))
            )
            valid = [
                j for j, (ids, z) in enumerate(paths) if z is not None and ids and ids[-1] == DOT
            ]
            for arm in ["feedback"] if live else ARMS:
                marker = arms["deduction" if live else arm]
                scores = [None] * len(batch)
                if valid:
                    cache = cache_batch(
                        model,
                        [dict(prompt=batch[j]) for j in valid],
                        [paths[j][0] for j in valid],
                        marker.arm == "deduction",
                    )
                    for j, z in zip(valid, gap(marker(model, cache)), strict=True):
                        scores[j] = z
                for r, (ids, _), v in zip(out, paths, scores, strict=True):
                    r[arm] = dict(
                        proof=enc.decode(ids), verdict=None if v is None else v > 0, margin=v
                    )
        yield from out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=1701, choices=SEEDS)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("prompt", nargs="*")
    args = cli.parse_args()
    if args.check:
        data = list(rows("adapt-test.jsonl"))[::65]
        with open(f"BTR-{args.seed}-tokens.csv") as f:
            ref = {(key(r), r["arm"]): r for r in csv.DictReader(f) if r["mode"] == "free"}
        for r, pred in zip(data, infer(args.seed, [r["prompt"] for r in data]), strict=True):
            for arm, p in pred.items():
                old = ref[key(r), arm]
                assert p["proof"] == enc.decode(json.loads(old["ids"]))
                assert p["verdict"] == (None if not old["gap"] else float(old["gap"]) > 0)
        print(args.seed, len(data), "prompts verified in all six modes")
    elif args.prompt:
        for pred in infer(args.seed, args.prompt):
            print(json.dumps(pred))
    else:
        cli.error("Provide a prompt or --check")
