"""Generate a proof with traversal, then score it with the chosen composition."""

import argparse
import json
import torch
from corpus import encode, enc
from decoding import generate
from four_adapter import DELIMITER
from four_eval import global_copy, evaluate_cache
from lg_adapter import model_for, SEEDS
from split_eval import load


@torch.no_grad()
def infer(seed, mode, prompts):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    original = model.h[8]
    traversal = global_copy(model, load(name, "traversal"))
    polarity = load(name, "polarity")
    for start in range(0, len(prompts), 64):
        batch = prompts[start : start + 64]
        model.h[8] = traversal
        out = list(generate(model, batch, 0, 32, mixed=False))
        if mode == "handoff":
            model.h[8] = original
        seqs = [
            encode(p + "\n") + ids + DELIMITER
            for p, (ids, g) in zip(batch, out, strict=True)
            if g is not None
        ]
        scores = iter(
            evaluate_cache(model, seqs, {"sign": polarity}, {"sign": 0})["sign"] if seqs else []
        )
        for ids, g in out:
            gap = None if g is None else next(scores)
            yield dict(proof=enc.decode(ids), verdict=None if gap is None else gap > 0, margin=gap)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt", nargs="+")
    cli.add_argument("--seed", type=int, choices=SEEDS, default=1701)
    cli.add_argument("--mode", choices=("combined", "handoff"), required=True)
    args = cli.parse_args()
    for result in infer(args.seed, args.mode, args.prompt):
        print(json.dumps(result))
