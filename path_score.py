"""Paired interventions grouped by early and late sign correctness."""

import numpy as np
import csv
from pathlib import Path
from terminal_score import read, SEEDS

ROOT = Path("paths")


def load(split, seed, suffix="paths"):
    name = f"BTR-{seed}-{split}"
    ref = np.load("signed/" + name + "-signed.npz")
    paths = np.load(ROOT / (name + "-" + suffix + ".npz"))
    data = dict(zip(paths["names"], paths["values"].T))
    np.testing.assert_allclose(data["identity"], ref["native"], atol=0.001)
    assert np.array_equal(data["identity"] > 0, ref["native"] > 0)
    assert np.isfinite(paths["values"]).all()
    records = [r for r in read(Path("signed") / (name + "-signed.csv")) if int(r["exact"])]
    data.update(
        early=ref["direction"][:, 8],
        gold=ref["gold"],
        native=ref["native"],
        group=np.array([r["group"] for r in records]),
        variant=np.array([r["variant"] for r in records]),
    )
    return data


def pool(runs):
    return {k: np.concatenate([d[k] for d in runs]) for k in runs[0]}


def score(d):
    y = d["gold"]
    early = (d["early"] > 0) == (y > 0)
    ok = (d["native"] > 0) == (y > 0)
    lost = early & ~ok
    both = early & ok
    for label, x in d.items():
        if (
            label in ("native", "early", "gold", "group", "variant")
            or ">" in label
            or label in ("plus", "minus", "randomplus", "randomminus")
        ):
            continue
        right = (x > 0) == (y > 0)
        change = (x - d["identity"]) * y
        yield dict(
            node=label,
            n=len(x),
            correct=int(right.sum()),
            fixed=int((right & ~ok).sum()),
            broke=int((~right & ok).sum()),
            lost_n=int(lost.sum()),
            recovered=int((right & lost).sum()),
            both_n=int(both.sum()),
            damaged=int((~right & both).sum()),
            true_gain=int((right & (y > 0)).sum() - (ok & (y > 0)).sum()),
            false_gain=int((right & (y < 0)).sum() - (ok & (y < 0)).sum()),
            net=int(right.sum() - ok.sum()),
            gap=change.mean(),
            lost_gap=change[lost].mean() if lost.any() else "",
        )


def paths(d):
    for tag, x in d.items():
        if not (tag.startswith("plus") or tag == "randomplus"):
            continue
        other = d[tag.replace("plus", "minus")]
        diff = x - other
        yield dict(
            receiver=tag.split(">")[-1] if ">" in tag else tag,
            n=len(x),
            mean=diff.mean(),
            median=np.median(diff),
            positive=int((diff > 0).sum()),
            forward=int(((x > 0) & (other < 0)).sum()),
            reverse=int(((x < 0) & (other > 0)).sum()),
        )


def write(name, rows):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    nodes, edges = [], []
    for split in ("language", "primary", "depth"):
        runs = [load(split, s) for s in SEEDS]
        for seed, d in zip([*SEEDS, "all"], [*runs, pool(runs)]):
            meta = dict(split=split, seed=seed)
            nodes.extend(dict(**meta, **r) for r in score(d))
            edges.extend(dict(**meta, **r) for r in paths(d))
    write("nodes", nodes)
    write("edges", edges)


if __name__ == "__main__":
    main()
