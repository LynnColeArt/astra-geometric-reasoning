"""Greedy inference using a private in-memory block 8 with the selected adapter folded in."""

import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from corpus import enc
from decoding import generate
from four_adapter import Adapter
from four_eval import global_copy
from lg_adapter import model_for


@torch.no_grad()
def infer(seed, weights, prompts):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    adapter = Adapter("both").cuda().eval()
    adapter.load_state_dict(load_file(str(weights)))
    model.h[8] = global_copy(model, adapter)
    for start in range(0, len(prompts), 64):
        for ids, gap in generate(model, prompts[start : start + 64], 0, 32, mixed=False):
            yield dict(
                proof=enc.decode(ids), verdict=None if gap is None else bool(gap > 0), margin=gap
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt", nargs="+")
    cli.add_argument("--seed", choices=(1701, 6019, 23887), type=int, default=1701)
    cli.add_argument("--objective", choices=("full", "proof"), default="full")
    args = cli.parse_args()
    weights = Path(f"BTR-{args.seed}-{args.objective}.safetensors")
    for result in infer(args.seed, weights, args.prompt):
        print(json.dumps(result))
