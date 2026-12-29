"""Frozen-protocol test on the substitution study samples."""

import csv
import random
import torch
from common import guard
from terminal_eval import ROOT, model_for, rows, trial, polarity, enc
from lg_adapter import SEEDS

HEADS = [(6, 9), (5, 5), (7, 10), (7, 1), (5, 1), (7, 2)]
PANELS = {
    "six": {i: [h for layer, h in HEADS if layer == i] for i in (5, 6, 7)},
    "all": {i: list(range(12)) for i in range(12)},
}


@torch.inference_mode()
def test(seed, split, size, arm="BTR"):
    name = f"{arm}-{seed}"
    model = model_for(name)
    data = list(rows(ROOT / (split + ".jsonl")))
    take = random.Random(1701).sample(range(len(data) // 4), size)
    part = [data[4 * i + j] for i in take for j in range(4)]
    writer = None
    with open(f"{name}-{split}-terminal.csv", "x") as f:
        for start in range(0, len(part), 256):
            guard()
            batch = part[start : start + 256]
            rules, metrics, out = trial(model, batch, "T", "first", PANELS)
            for j, (ids, pred, calls) in enumerate(out):
                r = batch[j]
                rec = dict(
                    name=name,
                    group=r["group"],
                    variant=r["variant"],
                    generated=enc.decode(ids),
                    pred=pred,
                    calls=calls,
                    rule0=rules[j][0][1],
                    rule1=rules[j][1][1],
                )
                if pred is not None:
                    pick, m, gaps = metrics[j]
                    assert pred == str(gaps["replay"] > 0)
                    if pick is not None:
                        assert pred == str(gaps["check"] > 0)
                    if not rec["generated"].endswith(". Answer"):
                        pick = None
                    votes = torch.stack([m[0, layer, h] for layer, h in HEADS])
                    diff = votes[:, 1] - votes[:, 0]
                    index = int(diff.sum() > 0)
                    signs = [polarity(rule[1]) for rule in rules[j]]
                    assert signs[0] != signs[1]
                    rec.update(
                        pick=pick,
                        proxy=index,
                        polarity=signs[index],
                        joint=signs[pick] if pick is not None else None,
                        **{f"h{layer}_{h}": float(d) for (layer, h), d in zip(HEADS, diff)},
                        **{
                            k: v
                            for k, v in gaps.items()
                            if pick is not None or k in ("replay", "check")
                        },
                    )
                if writer is None:
                    fields = (
                        list(rec)[:8]
                        + ["pick", "proxy", "polarity", "joint"]
                        + [f"h{layer}_{h}" for layer, h in HEADS]
                        + ["replay", "check"]
                        + [
                            a + b
                            for a in ("six", "all", "late")
                            for b in ("route", "foil", "block")
                        ]
                    )
                    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(rec)
            f.flush()
            print(name, split, start + len(batch), flush=True)


if __name__ == "__main__":
    for split, size in [("language", 64), ("primary", 128), ("depth", 128)]:
        for seed in SEEDS:
            test(seed, split, size)
    for seed in SEEDS:
        test(seed, "primary", 64, "TR")
