"""Counterfactual projection replacement at the Answer query with fixed proof text."""

import csv
import time
import copy
import torch
from common import guard, rows
from corpus import enc, encode
from decoding import generate
from four_adapter import proof
from four_adapter import prepare, sequence, prompt, DELIMITER
from four_eval import global_copy
from four_train import fingerprint
from four_score import key
from split_eval import model_for, load, SEEDS

MASKS = ["".join(s for i, s in enumerate("QKVO") if n >> i & 1) or "-" for n in range(16)]


def variants(p):
    result = {}
    for mask in MASKS:
        a = copy.deepcopy(p)
        for s in mask.strip("-"):
            del a.ops[s]
        result[mask] = a
    return result


def intervene(model, block, polarity, bare, seqs):
    original = model.h[8]
    base, _ = prepare(model, seqs)
    try:
        model.h[8] = block
        adapted, native = prepare(model, seqs)
        assert torch.equal(base[1], adapted[1])
        results = []
        for mask in MASKS:
            model.h[8] = original if "O" in mask else block
            cache = list(adapted)
            for i, s in enumerate("QKV", 2):
                if s in mask:
                    cache[i] = base[i]
            for test in ("retain", "literal", "replay"):
                cache[-1] = base[-1] if test == "replay" else adapted[-1]
                op = bare[mask] if test == "literal" else polarity
                z = op(model, cache)
                results.append(z[:, 1] - z[:, 0])
        results.append(native[:, 1] - native[:, 0])
        gaps = torch.stack(results, 1)
        assert torch.isfinite(gaps).all()
        return gaps.tolist()
    finally:
        model.h[8] = original


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    block = global_copy(model, load(name, "traversal"))
    p = load(name, "polarity")
    bare = variants(p)
    with open(name + "-split.csv") as f:
        prior = {
            key(r): r for r in csv.DictReader(f) if r["arm"] == "traversal" and r["mode"] == "free"
        }
    data = list(rows("adapt-test.jsonl"))
    start = time.monotonic()
    with open(name + "-isolate.csv", "x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["graph", "grammar", "flip", "subject", "mode", "gold", "trace"]
            + [test + "_" + m for m in MASKS for test in ("retain", "literal", "replay")]
            + ["traversal", "ids"]
        )
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]
            original = model.h[8]
            try:
                model.h[8] = block
                out = list(generate(model, [r["prompt"] for r in batch], 0, 32, mixed=False))
            finally:
                model.h[8] = original
            given = intervene(model, block, p, bare, [sequence(r) for r in batch])
            free = given.copy()
            changed = []
            for j, r in enumerate(batch):
                old = prior[key(r)]
                ids, gap = out[j]
                assert enc.decode(ids) == old["text"] and (gap is not None) == bool(old["gap"])
                assert (ids == proof(r) and gap is not None) == bool(int(old["trace"]))
                if ids != encode(old["text"]):
                    print("noncanonical", name, key(r), ids, flush=True)
                if not old["gap"]:
                    free[j] = [""] * 49
                elif old["trace"] == "0":
                    changed.append(j)
            if changed:
                seqs = [prompt(batch[j]) + out[j][0] + DELIMITER for j in changed]
                for j, z in zip(changed, intervene(model, block, p, bare, seqs), strict=True):
                    free[j] = z
            for j, r in enumerate(batch):
                k = key(r)
                writer.writerow([*k, "given", r["gold"], 1, *given[j], proof(r)])
                writer.writerow([*k, "free", r["gold"], prior[k]["trace"], *free[j], out[j][0]])
            f.flush()
            print(name, i + len(batch), round(time.monotonic() - start, 1), flush=True)
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
