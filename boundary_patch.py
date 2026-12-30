"""Patch matched pre-block-8 residuals, then recompute every downstream layer."""

import csv
import time
import torch
from boundary_trace import layout, SEPS
from lg_adapter import SEEDS, model_for
from common import rows, guard
from split_eval import load
from four_eval import global_copy
from four_score import key
from four_train import fingerprint


def evaluate(model, original, p, batch, sep):
    seqs, marks = zip(*(layout(r, sep) for r in batch))
    b = len(seqs)
    n = max(map(len, seqs))
    ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs], device="cuda")
    pad = torch.tensor([n - len(s) for s in seqs], device="cuda")
    t = torch.arange(n, device="cuda")
    valid = (t[None, :] >= pad[:, None])[:, None, None, :]
    mask = valid & (t[:, None] >= t[None, :])[None, None]
    x = model.wte(ids) + model.wpe((t[None, :] - pad[:, None]).clamp_min(0))
    for block in model.h[:8]:
        x, _ = block(x, mask, None)
    loc = torch.tensor([m + [n] * (4 - len(m)) for m in marks], device="cuda") + pad[:, None]
    dots = (t[None, None, :] == loc[:, :, None]).any(1)
    flip = torch.arange(b, device="cuda") ^ 2
    subj = flip ^ 3
    assert torch.equal(pad, pad[flip]) and torch.equal(dots, dots[flip])
    assert torch.equal(ids[dots], ids[flip][dots])

    def score(z, restore=None):
        ln = model.h[8].ln_1(z)
        q, k, v = model.h[8].attn.c_attn(ln).view(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        if restore is not None:
            frozen = original.attn.c_attn(ln).view(b, n, 3, 12, 64)[:, :, 1].transpose(1, 2)
            k = torch.where(restore[:, None, :, None], frozen, k)
        h = z
        later = []
        for i, block in enumerate(model.h[8:]):
            h, kv = block(h, mask, None)
            if i:
                later.append(tuple(a[:, :, :-1].contiguous() for a in kv))
        cache = (
            z[:, -1:],
            ln,
            q[:, :, -1:].contiguous(),
            k.contiguous(),
            v.contiguous(),
            valid,
            later,
        )
        logits = p(model, cache)
        return logits[:, 1] - logits[:, 0]

    results = {"shared": score(x), "restore": score(x, dots), "all_keys": score(x, valid[:, 0, 0])}

    def patch(m, donor=flip):
        return score(torch.where(m[:, :, None], x[donor], x))

    results["sign"] = patch(dots)
    if sep == ".":
        for j in range(4):
            results[f"step{j + 1}"] = patch(t[None, :] == loc[:, j : j + 1])
        results["final"] = patch(t[None, :] == n - 2)
        results["preceding"] = patch(dots.roll(-1, 1))
        results["answer"] = patch(t[None, :] == n - 1)
        results["subject_swap"] = patch(dots, subj)
        results["same_sign"] = patch(dots, subj ^ 2)
        results["full"] = score(x[flip])
        torch.testing.assert_close(
            results["full"], results["shared"][flip], atol=0.001, rtol=0.0001
        )
    result = torch.stack(list(results.values()), 1)
    assert torch.isfinite(result).all()
    return (
        list(results),
        result.tolist(),
        ((pad == pad[subj]) & (dots == dots[subj]).all(1)).tolist(),
    )


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    p = load(name, "polarity")
    data = list(rows("adapt-test.jsonl"))
    for i, r in enumerate(data):
        assert r["proof"] == data[i ^ 2]["proof"] and r["gold"] != data[i ^ 2]["gold"]
        assert r["gold"] != data[i ^ 1]["gold"] and r["gold"] == data[i ^ 3]["gold"]
    start = time.monotonic()
    with open(name + "-patch.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]
            for sep, tag in SEPS.items():
                names, z, matched = evaluate(model, original, p, batch, sep)
                if i == 0 and tag == "dot":
                    w.writerow(
                        [
                            "graph",
                            "grammar",
                            "flip",
                            "subject",
                            "gold",
                            "depth",
                            "matched",
                            "sep",
                            *names,
                        ]
                    )
                    width = len(names)
                for r, g, ok in zip(batch, z, matched, strict=True):
                    if tag == "dot":
                        for j in range(len(r["proof"]), 4):
                            assert g[4 + j] == g[0]
                            g[4 + j] = ""
                        if not ok:
                            g[names.index("subject_swap")] = g[names.index("same_sign")] = ""
                    w.writerow(
                        [
                            *key(r),
                            r["gold"],
                            len(r["proof"]),
                            int(ok),
                            tag,
                            *g,
                            *([""] * (width - len(g))),
                        ]
                    )
            f.flush()
            print(name, i + len(batch), round(time.monotonic() - start, 1), flush=True)
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
