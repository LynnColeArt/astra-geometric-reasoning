"""Paired, sign-oriented causal contrasts with whole-graph resampling."""

import csv
from pathlib import Path
import numpy as np
from token_score import read, GRAMMARS, SEEDS, key, audit, frozen

ROOT = Path("routing")


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def load():
    ref = audit()
    data = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "routing.log")[name] == frozen(Path("factorial/run.log"))[name]
        prior = {
            key(r): float(r["gap"])
            for r in read(Path("factorial") / (name + "-factorial.csv"))
            if r["stop"] == "oracle" and int(r["exact"])
        }
        expected = {(i, g, s) for i, g, f, s in prior if (i, g, 1 - f, s) in prior}
        records = list(read(ROOT / (name + "-routing.csv")))
        assert len(records) == 4 * len(expected)
        for j in range(0, len(records), 4):
            for u, r in enumerate(records[j : j + 4]):
                k = int(r["graph"]), r["grammar"], int(r["subject"])
                i, g, s = k
                if not u:
                    expected.remove(k)
                    group = k
                q, d = divmod(u, 2)
                assert group == k and q == int(r["q"]) and d == int(r["d"])
                if q != d:
                    f = int(ref[i, g, 0, s]["gold"] != q)
                    a, b = float(r["base"]), prior[i, g, f, s]
                    assert abs(a - b) < 0.001 and (a > 0) == (b > 0)
                data.append(dict(r, seed=seed))
        assert not expected
    return data


def score():
    data = load()

    def arr(k, dtype=float):
        return np.array([r[k] for r in data], dtype=dtype).reshape(-1, 4)

    seed = arr("seed", str)[:, 0]
    graph = arr("graph", int)[:, 0]
    grammar = arr("grammar", str)[:, 0]
    z = arr("base")
    assert np.isfinite(z).all()
    weights = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000)
    summaries = []
    cells = []
    seed_stats = []
    for label, forms in [
        ("held", GRAMMARS[:4]),
        ("familiar", GRAMMARS[4:]),
        *((g, [g]) for g in GRAMMARS),
    ]:
        group = np.isin(grammar, forms)
        for u in range(4):
            a = z[group, u]
            cells.append(
                dict(
                    group=label,
                    q=u // 2,
                    d=u % 2,
                    n=len(a),
                    mean=a.mean(),
                    true_rate=(a > 0).mean(),
                    accuracy=((a > 0) == u // 2).mean(),
                )
            )
        for role, bit in [("query", 2), ("distractor", 1)]:
            direction = 1 - 2 * ((np.arange(4) & bit) > 0).astype(int)
            donor = z[:, np.arange(4) ^ bit]
            aligned = arr(role + "_aligned").astype(bool)
            assert (aligned == aligned[:, :1]).all()
            variants = {"input": donor}
            for col in data[0]:
                if not col.startswith(role + "_") or col.endswith("aligned"):
                    continue
                tag = col.split("_")[1]
                v = arr(col)
                if tag[0] in "KV" and not tag.startswith("KV"):
                    assert (np.isfinite(v) == aligned).all()
                else:
                    assert np.isfinite(v).all()
                variants[tag] = v
            for tag, v in variants.items():
                use = group & np.isfinite(v).all(1)
                if not use.any():
                    continue
                diff = (v - z) * direction
                effect = diff.mean(1)
                a = effect[use]
                g = graph[use]
                sums = np.bincount(g, a, minlength=64)
                counts = np.bincount(g, minlength=64)
                denom = weights @ counts
                ci = np.quantile((weights @ sums)[denom > 0] / denom[denom > 0], [0.025, 0.975])
                row = dict(
                    group=label,
                    role=role,
                    patch=tag,
                    n=len(a),
                    effect=a.mean(),
                    low=ci[0],
                    high=ci[1],
                    positive=(a > 0).mean(),
                    flip=((v[use] > 0) != (z[use] > 0)).mean(),
                    abs_shift=np.abs(diff[use]).mean(),
                    other_negative=diff[use][:, (np.arange(4) & (bit ^ 3)) == 0].mean(),
                    other_positive=diff[use][:, (np.arange(4) & (bit ^ 3)) > 0].mean(),
                )
                summaries.append(row)
                for s in SEEDS:
                    m = use & (seed == s)
                    if m.any():
                        seed_stats.append(
                            dict(
                                group=label,
                                role=role,
                                patch=tag,
                                seed=s,
                                n=m.sum(),
                                effect=effect[m].mean(),
                            )
                        )
    save("effects", summaries)
    save("seeds", seed_stats)
    save("cells", cells)


if __name__ == "__main__":
    score()
