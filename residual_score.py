"""Paired causal effects, conditional restorations and graph bootstrap."""

from pathlib import Path
import csv
import numpy as np
from token_score import read, SEEDS, frozen

ROOT = Path("residual")


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def load():
    data = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "residual.log")[name] == frozen(Path("routing/routing.log"))[name]
        prior = {
            (int(r["graph"]), int(r["subject"]), int(r["q"]), int(r["d"])): float(r["base"])
            for r in read(Path("routing") / (name + "-routing.csv"))
            if r["grammar"] == "property_first"
        }
        pair = read(ROOT / (name + "-pair.csv"))
        assert frozen(ROOT / "pair.log")[name] == frozen(ROOT / "residual.log")[name]
        for j, (r, t) in enumerate(zip(read(ROOT / (name + "-residual.csv")), pair, strict=True)):
            assert all(r[k] == t[k] for k in ["graph", "grammar", "subject", "q", "d", "base"])
            r.update(t)
            k = tuple(int(r[s]) for s in ("graph", "subject", "q", "d"))
            if j % 4 == 0:
                group = k[:2]
            assert k == (*group, *divmod(j % 4, 2)) and r["grammar"] == "property_first"
            p = prior.pop(k)
            assert abs(float(r["base"]) - p) < 0.001 and (float(r["base"]) > 0) == (p > 0)
            data.append(dict(r, seed=seed))
        assert not prior
    assert len(data) == 1460
    return data


def score():
    data = load()

    def arr(k, dtype=float):
        return np.array([r[k] for r in data], dtype=dtype).reshape(-1, 4)

    seed = arr("seed", str)[:, 0]
    g = arr("graph", int)[:, 0]
    z = arr("base")
    donor = z[:, [2, 3, 0, 1]]
    assert abs(donor - arr("post11")).max() < 0.001
    weights = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000)
    denom = weights @ np.bincount(g, minlength=64)
    results = []
    details = []

    def add(i, name, patched, reference):
        d = (patched - reference) * [1, 1, -1, -1]
        a = d.mean(1)
        assert np.isfinite(d).all()
        draws = (weights @ np.bincount(g, a, minlength=64)) / denom
        low, high = np.quantile(draws, [0.025, 0.975])
        results.append(
            dict(
                block=i,
                patch=name,
                effect=a.mean(),
                low=low,
                high=high,
                negative_d=d[:, ::2].mean(),
                positive_d=d[:, 1::2].mean(),
                abs_shift=np.abs(d).mean(),
                flips=int(((patched > 0) != (reference > 0)).sum()),
                **{"seed" + s: a[seed == s].mean() for s in SEEDS},
            )
        )
        for sign in [0, 1]:
            for s in SEEDS:
                m = seed == s
                details.append(
                    dict(
                        block=i, patch=name, seed=s, d=sign, n=m.sum(), effect=d[m, sign::2].mean()
                    )
                )

    add(-1, "input", donor, z)
    pre = arr("pre0")
    assert abs(pre - z).max() < 0.001
    for i in range(12):
        assert abs(arr(f"self{i}") - z).max() < 0.001
        post = arr(f"post{i}")
        add(i, "incoming", pre, z)
        add(i, "outgoing", post, z)
        add(i, "increment", post, pre)
        for tag in ("prefix", "att", "mlp", "joint"):
            add(i, tag, arr(f"{tag}{i}"), z)
        for tag in ("restoreA", "restoreM"):
            add(i, tag, post, arr(f"{tag}{i}"))
        pre = post
    assert abs(arr("full") - donor).max() < 0.001
    add(-2, "pair", arr("pair"), z)
    add(-2, "outside", arr("outside"), z)
    add(-2, "remove_pair", donor, arr("outside"))
    save("effects", results)
    save("strata", details)


if __name__ == "__main__":
    score()
