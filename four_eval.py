"""Test proof-supplied and autoregressive behavior with answer-only and global updates."""

from copy import deepcopy
import csv
import time
import torch
from safetensors.torch import load_file
from four_adapter import Adapter, ARMS, prepare, sequence, proof, prompt, DELIMITER
from decoding import generate
from corpus import enc
from common import rows, guard
from lg_adapter import SEEDS, model_for
from four_train import fingerprint


def global_copy(model, adapter):
    """Return a private block with low-rank matrices added at every token."""
    block = deepcopy(model.h[8])
    heads = list(adapter.heads)
    for op, update in adapter.ops.items():
        delta = update.b.weight @ update.a.weight
        if op == "O":
            proj = block.attn.c_proj.weight.view(768, 12, 64)
            proj[:, heads] += delta.view(768, 4, 64)
        else:
            proj = block.attn.c_attn.weight.view(3, 12, 64, 768)
            proj["QKV".index(op), heads] += delta.view(4, 64, 768)
    return block


def evaluate_cache(model, seqs, adapters, checks):
    cache, base = prepare(model, seqs)
    logits = {"native": base}
    for name, adapter in adapters.items():
        z = adapter(model, cache)
        logits[name] = z
        if name != "output":
            merged = adapter(model, cache, fold=True)
            delta = (merged - z).abs().max().item()
            checks[name] = max(checks[name], delta)
            torch.testing.assert_close(merged, z, atol=0.002, rtol=0.0001)
            assert torch.equal(merged.argmax(1), z.argmax(1))
    return {k: (v[:, 1] - v[:, 0]).tolist() for k, v in logits.items()}


@torch.no_grad()
def test(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    data = list(rows("adapt-test.jsonl"))
    adapters = {}
    for arm in ARMS:
        a = Adapter(arm).cuda().eval()
        a.load_state_dict(load_file(name + "-" + arm + ".safetensors"))
        adapters[arm] = a
    checks = dict.fromkeys(ARMS, 0)
    custom = global_copy(model, adapters["both"])
    original = model.h[8]
    start = time.monotonic()
    with open(name + "-held.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["graph", "grammar", "subject", "flip", "gold", "mode", "arm", "trace", "gap", "text"]
        )
        for i in range(0, len(data), 128):
            guard()
            part = data[i : i + 128]
            seqs = [sequence(r) for r in part]
            given = evaluate_cache(model, seqs, adapters, checks)
            queries = [r["prompt"] for r in part]
            native = list(generate(model, queries, 0, 32, mixed=False))
            free = {arm: list(gaps) for arm, gaps in given.items()}
            different = [
                j for j, (ids, g) in enumerate(native) if g is not None and ids != proof(part[j])
            ]
            if different:
                alt = evaluate_cache(
                    model,
                    [prompt(part[j]) + native[j][0] + DELIMITER for j in different],
                    adapters,
                    checks,
                )
                for arm, val in alt.items():
                    for j, g in zip(different, val, strict=True):
                        free[arm][j] = g
            try:
                model.h[8] = custom
                full = list(generate(model, queries, 0, 32, mixed=False))
                z = prepare(model, seqs)[1]
                given["global"] = (z[:, 1] - z[:, 0]).tolist()
            finally:
                model.h[8] = original
            for j, r in enumerate(part):
                key = [r[k] for k in ("graph", "grammar", "subject", "flip", "gold")]
                for arm, vals in given.items():
                    w.writerow(key + ["given", arm, 1, vals[j], ""])
                    ids, gap = (full if arm == "global" else native)[j]
                    exact = int(ids == proof(r) and gap is not None)
                    if arm != "global" and gap is not None:
                        assert (free["native"][j] > 0) == (gap > 0)
                        gap = free[arm][j]
                    w.writerow(key + ["free", arm, exact, gap, enc.decode(ids)])
            print(name, i + len(part), round(time.monotonic() - start, 1), flush=True)
            f.flush()
    assert before == fingerprint(model)
    print(name, "frozen", before, "merge_errors", checks, flush=True)


if __name__ == "__main__":
    for s in SEEDS:
        test(s)
