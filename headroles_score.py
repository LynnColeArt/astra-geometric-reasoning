"""Paired effects with graph bootstrap pointwise and simultaneous bands."""

import csv
from pathlib import Path
import numpy as np
from token_score import read, SEEDS, frozen

ROOT = Path("headroles")


def load():
    arrays = []
    cols = None
    ids = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "heads.log")[name] == frozen(Path("residual/residual.log"))[name]
        path = ROOT / (name + "-heads.csv")
        with path.open() as f:
            labels = next(csv.reader(f))
        if arrays:
            assert labels == cols
        cols = labels
        patches = [s for s in cols if ":" in s]
        assert len(set(patches)) == len(patches) == 1404
        prior = read(Path("residual") / (name + "-residual.csv"))
        records = []
        for j, (r, old) in enumerate(zip(read(path), prior, strict=True)):
            assert all(r[k] == old[k] for k in ["graph", "grammar", "subject", "q", "d"])
            assert r["grammar"] == "property_first" and (int(r["q"]), int(r["d"])) == divmod(
                j % 4, 2
            )
            assert float(r["base"]) == float(old["base"])
            for i in (6, 7):
                assert abs(float(r[f"control{i}"]) - float(old[f"att{i}"])) < 0.001
                assert abs(float(r[f"{i}:O:all:joint"]) - float(old[f"att{i}"])) < 0.001
            if j % 4 == 0:
                ids.append((seed, int(r["graph"]), r["subject"]))
            assert ids[-1] == (seed, int(r["graph"]), r["subject"])
            records.append([float(r[k]) for k in ["base", *patches]])
        arrays.append(np.array(records))
    assert len(ids) == len(set(ids)) == 365
    x = np.concatenate(arrays).reshape(365, 4, -1)
    assert np.isfinite(x).all()
    return ids, patches, x[:, :, 0:1], x[:, :, 1:]


def joint():
    ids = []
    data = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "joint.log")[name] == frozen(ROOT / "heads.log")[name]
        prior = read(Path("residual") / (name + "-pair.csv"))
        for j, (r, old) in enumerate(zip(read(ROOT / (name + "-joint.csv")), prior, strict=True)):
            assert all(r[k] == old[k] for k in ["graph", "grammar", "subject", "q", "d", "base"])
            assert abs(float(r["KV:prefix:joint"]) - float(old["pair"])) < 0.001
            if j % 4 == 0:
                ids.append((seed, int(r["graph"]), r["subject"]))
            data.append(r)
    patches = [k for k in data[0] if ":" in k]
    assert len(patches) == 54 and len(ids) == 365
    x = np.array([[float(r[k]) for k in ["base", *patches]] for r in data]).reshape(365, 4, -1)
    assert np.isfinite(x).all()
    return ids, ["6+7:" + p for p in patches], x[:, :, :1], x[:, :, 1:]


def score(inputs, filename):
    ids, patches, z, v = inputs
    seed, graph, _ = zip(*ids)
    graph = np.array(graph)
    d = (v - z) * np.array([1, 1, -1, -1])[None, :, None]
    a = d.mean(1)
    totals = np.zeros((64, len(patches)))
    np.add.at(totals, graph, a)
    weights = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000)
    draws = (weights @ totals) / (weights @ np.bincount(graph, minlength=64))[:, None]
    effect = a.mean(0)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    radius = np.quantile(np.abs(draws - effect).max(1), 0.95)
    print("simultaneous half width", radius)
    columns = dict(
        effect=effect,
        low=lo,
        high=hi,
        sim_low=effect - radius,
        sim_high=effect + radius,
        negative_d=d[:, ::2].mean((0, 1)),
        positive_d=d[:, 1::2].mean((0, 1)),
        flips=((v > 0) != (z > 0)).sum((0, 1)),
        abs_shift=np.abs(d).mean((0, 1)),
        **{"seed" + s: a[np.array(seed) == s].mean(0) for s in SEEDS},
    )
    with (ROOT / filename).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["block", "operation", "role", "head", *columns])
        for k, row in zip(patches, zip(*columns.values()), strict=True):
            w.writerow([*k.split(":"), *row])
    print("outside band", sum(abs(effect) > radius))


if __name__ == "__main__":
    score(load(), "effects.csv")
    score(joint(), "joint.csv")
