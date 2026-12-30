"""Verify matched baselines and score layer probes, causal swaps and separator controls."""

import csv
import json
from pathlib import Path
import numpy as np
from four_score import SEEDS, HELD, audit
from full_check import frozen

ROOT = Path("boundary")
SEPS = ["dot", "semi", "comma", "bar"]


def save(name, rows):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores():
    audit()
    data = [json.loads(line) for line in open("adapter/adapt-test.jsonl")]
    train = [json.loads(line) for line in open("adapter/adapt-train.jsonl")]
    vocab = sorted({c for r in train for c in r["proof"]})
    ids = {c: i for i, c in enumerate(vocab)}
    labels = [
        (r["grammar"], i + 1, len(r["proof"]), ids.get(c, -1), r["gold"])
        for r in data
        for i, c in enumerate(r["proof"])
    ]
    grammar, step, depth, cat, sign = [np.array(v) for v in zip(*labels)]
    where = {"all": step > 0, "final": step == depth, "earlier": step < depth}
    for i in range(1, 5):
        where[f"step{i}"] = step == i
        for d in range(max(i, 2), 5):
            where[f"{i}of{d}"] = (step == i) & (depth == d)
    groups = {
        "held": np.isin(grammar, HELD),
        "familiar": ~np.isin(grammar, HELD),
        **{g: grammar == g for g in HELD},
    }
    preds = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "trace.log")[name] == frozen(Path("isolation/isolate.log"))[name]
        a = np.load(ROOT / (name + "-boundary.npz"))
        assert (
            list(a["vocab"]) == vocab
            and np.array_equal(cat, a["category"])
            and np.array_equal(sign, a["sign"])
        )
        preds.append(np.stack([a[s] for s in SEPS]))
    x = np.stack(preds)
    assert np.isfinite(x).all()
    metrics = np.stack(
        [
            x[..., 0] == cat[:, None],
            (x[..., 1] > 0) == sign[:, None],
            x[..., 2] == cat[:, None],
            (x[..., 3] > 0) == sign[:, None],
        ],
        -1,
    )
    result = []
    for group, g in groups.items():
        for pos, m in where.items():
            select = m & g
            means = metrics[:, :, select].mean(2)
            for j, seed in enumerate([*SEEDS, "all"]):
                z = means.mean(0) if seed == "all" else means[j]
                for s, sep in enumerate(SEPS):
                    for layer, values in enumerate(z[s]):
                        result.append(
                            dict(
                                group=group,
                                position=pos,
                                seed=seed,
                                separator=sep,
                                block=layer,
                                n=int(select.sum()) * (3 if seed == "all" else 1),
                                **dict(
                                    zip(
                                        ["category", "sign", "shuffled_category", "shuffled_sign"],
                                        values,
                                    )
                                ),
                            )
                        )
    save("probes", result)


if __name__ == "__main__":
    scores()
