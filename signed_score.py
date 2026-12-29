"""Check archived proof identity and score fixed-direction edits and projection replacements."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from score import interval
from terminal_score import SAMPLES, SEEDS, read

DIR = Path("signed")


def save(filename, rows):
    with (DIR / (filename + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scores(ref, arm, split, seed, size):
    path = f"{arm}-{seed}-{split}"
    raw = read(DIR / (path + "-signed.csv"))
    old = read(Path("terminal") / (path + "-terminal.csv"))
    first = [
        r
        for r in read(Path("substitution") / (path + ".csv"))
        if r["mode"] == "first" and r["task"] == "T"
    ]
    assert len(raw) == len(old) == len(first) == size * 4
    z = dict(np.load(DIR / (path + "-signed.npz")))
    if split == "language":
        extra = dict(np.load(DIR / f"{arm}-{seed}-checks.npz"))
        for k in ("direction", "ridge"):
            assert np.array_equal(extra["literal_" + k] > 0, z[k][:, -1] > 0)
        assert np.array_equal(extra["original"] > 0, z["native"] > 0)
        assert np.array_equal(extra["swapped"] > 0, z["native"] < 0)
        for k, v in extra.items():
            if k.startswith("transfer_"):
                assert np.array_equal(v > 0, z[k.split("_")[1]][:, int(k.split("_")[-1])] > 0)
        z.update(extra)
    exact = []
    for row, prior, baseline in zip(raw, old, first):
        assert all(
            row[k] == prior[k] == baseline[k]
            for k in ("group", "variant", "generated", "pred", "calls")
        )
        assert row["exact"] == baseline["trace"]
        if int(row["exact"]):
            exact.append(prior)
    assert all(len(v) == len(exact) and np.isfinite(v).all() for v in z.values())
    keys = [ref[r["group"], int(r["variant"])] for r in exact]
    assert [q["gold"] for q in keys] == list(map(str, z["gold"] > 0))
    assert [r["pred"] for r in exact] == list(map(str, z["native"] > 0))
    assert [r["polarity"] for r in exact] == list(map(str, z["sign"] > 0))
    assert z["error"].max() < 0.001
    for name in ("period_identity", "answer_identity"):
        assert np.array_equal(z[name] > 0, z["native"] > 0)
    np.testing.assert_allclose(z["lens"][:, -1], z["native"], atol=0.001)
    z["templates"] = np.array([q["template"] for q in keys])
    return z


def auc(x, y):
    plus = x[y > 0]
    minus = np.sort(x[y < 0])
    return np.mean(np.searchsorted(minus, plus) + np.searchsorted(minus, plus, side="right")) / (
        2 * len(minus)
    )


def metrics(z, x):
    y = z["gold"]
    base = (z["native"] > 0) == (y > 0)
    ok = (x > 0) == (y > 0)
    return dict(
        n=len(y),
        correct=int(ok.sum()),
        gain=int((~base & ok).sum()),
        loss=int((base & ~ok).sum()),
        positive=int(ok[y > 0].sum()),
        negative=int(ok[y < 0].sum()),
        true_rate=(x > 0).mean(),
        accuracy=ok.mean(),
    )


def report(samples=SAMPLES, seeds=SEEDS):
    layers, results, contrasts = [], [], []
    with gzip.open("substitution/reference.json.gz") as f:
        ref = {(q["group"], q["variant"]): q for q in json.load(f)}
    for arm, split, n in samples:
        runs = [scores(ref, arm, split, seed, n) for seed in seeds]
        pooled = {key: np.concatenate([r[key] for r in runs]) for key in runs[0]}
        print(arm, split, len(pooled["gold"]), "max attention error", pooled["error"].max())
        for seed, z in zip([*seeds, "all"], [*runs, pooled]):
            meta = dict(arm=arm, split=split, seed=seed)
            for k in ("direction", "ridge", "shuffled", "lens"):
                for j in range(24):
                    x = z[k][:, j]
                    layers.append(
                        dict(
                            **meta,
                            position="period" if j < 12 else "answer",
                            block=j % 12,
                            method=k,
                            auc=auc(x, z["gold"]) if seed != "all" else "",
                            **metrics(z, x),
                        )
                    )
            conditions = {
                k: v
                for k, v in z.items()
                if k in ("native", "sign")
                or k.startswith(
                    ("period_", "answer_", "orthogonal_", "transfer_", "pretrained", "swapped")
                )
            }
            for k in ("direction", "ridge", "shuffled"):
                conditions["projection_" + k] = z[k][:, -1]
            for name, x in conditions.items():
                results.append(dict(**meta, mode=name, **metrics(z, x)))
                if seed == "all":
                    y = z["gold"] > 0
                    delta = ((x > 0) == y).astype(float) - ((z["native"] > 0) == y)
                    low, high = interval(delta, z["templates"])
                    contrasts.append(
                        dict(
                            arm=arm, split=split, mode=name, delta=delta.mean(), low=low, high=high
                        )
                    )
    save("layers", layers)
    save("scores", results)
    save("contrasts", contrasts)


if __name__ == "__main__":
    report()
