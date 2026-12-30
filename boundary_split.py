"""Change earlier separators or only the final separator while holding token count fixed."""

import csv
import torch
from boundary_trace import layout, SEPS
from four_adapter import prepare
from four_eval import global_copy
from four_train import fingerprint
from four_score import key
from common import rows, guard
from split_eval import load, model_for, SEEDS
from corpus import encode


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    p = load(name, "polarity")
    data = list(rows("adapt-test.jsonl"))
    with open(name + "-separate.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["graph", "grammar", "flip", "subject", "gold", "sep", "scope", "gap"])
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]
            for sep, tag in SEPS.items():
                for scope in ["none"] if tag == "dot" else ["earlier", "final"]:
                    inputs = []
                    for r in batch:
                        ids, marks = layout(r)
                        for k in marks[:-1] if scope == "earlier" else marks[-1:]:
                            assert ids[k] == 13
                            ids[k] = encode(sep)[0]
                        inputs.append(ids)
                    cache, _ = prepare(model, inputs)
                    z = p(model, cache)
                    assert torch.isfinite(z).all()
                    for r, g in zip(batch, (z[:, 1] - z[:, 0]).tolist(), strict=True):
                        w.writerow([*key(r), r["gold"], tag, scope, g])
            print(name, i + len(batch), flush=True)
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
