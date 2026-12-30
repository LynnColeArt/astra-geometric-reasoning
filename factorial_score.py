"""Paired graph estimates, verified-only probes and sign reversal diagnostics."""

import csv
from pathlib import Path
import numpy as np
from token_score import read, GROUPS, GRAMMARS, key, SEEDS, audit, frozen, bygraph, METRICS

ROOT = Path("factorial")


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def evaluate():
    ref = audit()
    x = np.full((4, 3, 64, 6, 2, 2, 4), np.nan)
    traces = []
    for si, seed in enumerate(SEEDS):
        name = "BTR-" + seed
        for log in ["run", "trace"]:
            assert frozen(ROOT / (log + ".log"))[name] == frozen(Path("split/eval.log"))[name]
        old = {key(r): r for r in read(Path("stop") / (name + "-stop.csv"))}
        verified = {}
        for r in read(ROOT / (name + "-factorial.csv")):
            k = key(r)
            graph, g, f, s = k
            y = ref[k]["gold"]
            stop = r["stop"]
            arm = ["learned", "oracle"].index(stop)
            assert y == int(r["gold"]) and int(r["cut"]) == int(old[k][stop + "_stop"] or 0)
            exact = int(r["exact"])
            if arm and exact:
                verified[k] = float(r["gap"])
            for a, pred in [
                (arm, float(r["gap"]) > 0 if r["gap"] else None),
                (arm + 2, int(r["sign"]) if r["sign"] else None),
            ]:
                row = x[a, si, graph, GRAMMARS.index(g), f, s]
                assert np.isnan(row).all()
                row[:] = [pred == y, exact, exact and pred == y, pred is not None]
        z = np.load(ROOT / (name + "-residual.npz"))
        assert np.isfinite(z["scores"]).all() and np.isfinite(z["lens"]).all()
        assert len(verified) == len(z["keys"])
        for (i, g, f, s), scores, lens in zip(z["keys"], z["scores"], z["lens"], strict=True):
            k = int(i), str(g), int(f), int(s)
            gap = verified.pop(k)
            assert abs(gap - lens[-1, 1]) < 0.005
            y = ref[k]["gold"]
            traces.append((si, *k, y, (gap > 0) == y, gap, scores, lens))
        assert not verified
    assert np.isfinite(x).all()
    summary = []
    effects = []
    weights = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000) / 64
    for group, sl in GROUPS:
        vals = []
        for arm, data in zip("ABCD", x):
            v = bygraph(data[:, :, sl])
            vals.append(v)
            for label, sub in [("all", v), *zip(SEEDS, v[:, None])]:
                rates = dict(zip(METRICS, sub.mean((0, 1))))
                summary.append(
                    dict(
                        group=group,
                        seed=label,
                        arm=arm,
                        **rates,
                        conditional=rates["answer"] / rates["valid"],
                    )
                )
        a, b, c, d = vals
        for label, diff in zip(
            ["B-A", "C-A", "D-B", "D-C", "D-C-B+A"], [b - a, c - a, d - b, d - c, d - c - b + a]
        ):
            means = diff.mean(0)
            lo, hi = np.quantile(weights @ means, [0.025, 0.975], axis=0)
            for m, v, lower, h in zip(METRICS, means.mean(0), lo, hi):
                effects.append(dict(group=group, effect=label, metric=m, mean=v, low=lower, high=h))
    save("summary", summary)
    save("effects", effects)
    diagnostics(traces)


def diagnostics(traces):
    result = []
    paired = []
    seeds = []
    for label, sl in GROUPS:
        data = [r for r in traces if r[2] in GRAMMARS[sl]]
        y, ok, gap = [np.array([r[i] for r in data]) for i in (5, 6, 7)]
        scores, lens = [np.stack([r[i] for r in data]) for i in (8, 9)]
        ids = {r[:5]: i for i, r in enumerate(data)}
        pairs = [
            (i, ids[si, g, w, 1, s])
            for (si, g, w, f, s), i in ids.items()
            if f == 0 and (si, g, w, 1, s) in ids
        ]
        left, right = np.array(pairs).T
        assert (y[left] != y[right]).all()
        mixed = ok[left] != ok[right]
        for j in range(12):
            for t, site in enumerate(["terminal", "answer"]):
                p, sh, cat = scores[:, j, t].T
                margin = lens[:, j, t]
                for group, m in [("all", np.ones_like(ok)), ("success", ok), ("failure", ~ok)]:
                    if not m.any():
                        continue
                    result.append(
                        dict(
                            group=label,
                            outcome=group,
                            block=j,
                            site=site,
                            n=m.sum(),
                            positive=y[m].mean(),
                            category=cat[m].mean(),
                            balanced=np.mean([((p[m & (y == v)] > 0) == v).mean() for v in [0, 1]])
                            if len(set(y[m])) == 2
                            else None,
                            true_predicted=(gap[m] > 0).mean(),
                            probe=((p[m] > 0) == y[m]).mean(),
                            shuffle=((sh[m] > 0) == y[m]).mean(),
                            lens=((margin[m] > 0) == y[m]).mean(),
                            signed_margin=((2 * y[m] - 1) * margin[m]).mean(),
                            correct=int(((p[m] > 0) == y[m]).sum()),
                        )
                    )
                for method, v in [
                    ("probe", p),
                    ("shuffle", sh),
                    ("lens", margin),
                    ("deployed", gap),
                ]:
                    if method == "deployed" and (j, t) != (11, 1):
                        continue
                    hits = ((v > 0) == y).astype(int)
                    counts = np.bincount(hits[left] + hits[right], minlength=3)
                    rank = (v[left] - v[right]) * (2 * y[left] - 1)
                    if method == "deployed":
                        for si, seed in enumerate(SEEDS):
                            select = np.array([data[i][0] == si for i in left])
                            a = rank[select]
                            seeds.append(
                                dict(
                                    group=label,
                                    seed=seed,
                                    n=len(a),
                                    ranking=((a > 0) + 0.5 * (a == 0)).mean(),
                                    both_right=int(
                                        (hits[left[select]] * hits[right[select]]).sum()
                                    ),
                                )
                            )
                    paired.append(
                        dict(
                            group=label,
                            block=j,
                            site=site,
                            method=method,
                            n=len(rank),
                            both_wrong=counts[0],
                            same_answer=counts[1],
                            both_right=counts[2],
                            mixed_n=mixed.sum(),
                            mixed_ranking=((rank[mixed] > 0) + 0.5 * (rank[mixed] == 0)).mean()
                            if mixed.any()
                            else None,
                            ranking=((rank > 0) + 0.5 * (rank == 0)).mean(),
                        )
                    )
    save("diagnostics", result)
    save("paired", paired)
    save("seed_pairs", seeds)


if __name__ == "__main__":
    evaluate()
