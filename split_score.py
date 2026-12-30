"""Audit factorial runs and bootstrap paired contrasts by graph."""

from pathlib import Path
import csv
import numpy as np
from four_score import SEEDS, GRAMMARS, key, audit, read
from full_score import inspect_row, bygraph, METRICS, records as archived

ROOT = Path("split")
ARMS = [
    "native",
    "traversal",
    "polarity",
    "combined",
    "handoff",
    "joint",
    "previous",
    "prior_polarity",
]
PAIRS = [
    ("traversal", "native"),
    ("polarity", "native"),
    ("polarity", "prior_polarity"),
    ("combined", "native"),
    ("combined", "traversal"),
    ("combined", "polarity"),
    ("combined", "joint"),
    ("combined", "previous"),
    ("handoff", "combined"),
    ("handoff", "polarity"),
    ("handoff", "joint"),
    ("handoff", "previous"),
    ("joint", "previous"),
]


def records(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (ROOT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(seeds):
    ref = audit()
    scores = np.full((len(seeds), 2, len(ARMS), 64, 6, 2, 2, 4), -1, dtype=np.int8)
    chosen = []
    for j, seed in enumerate(seeds):
        prefix = "BTR-" + seed
        for label in ("traversal", "polarity", "joint"):
            curve = records(prefix + "-" + label + "-curve.csv")
            assert [int(r["epoch"]) for r in curve] == list(range(13))
            best = min(curve, key=lambda r: float(r["dev_loss"]))
            chosen.append(
                dict(seed=seed, arm=label, epoch=best["epoch"], dev_loss=best["dev_loss"])
            )
        prior = {
            (r["arm"], r["mode"], key(r)): r
            for r in read(prefix + "-held")
            if r["arm"] in ("native", "both")
        }
        current = {}
        for r in records(prefix + "-split.csv"):
            label, mode, k = r["arm"], r["mode"], key(r)
            idx = (label, mode, k)
            assert idx not in current
            current[idx] = r
            if label in ("native", "polarity"):
                old = prior["both" if label == "polarity" else "native", mode, k]
                assert r["text"] == old["text"]
                assert inspect_row(r, ref)[1::2] == inspect_row(old, ref)[1::2]
                if label == "native":
                    assert inspect_row(r, ref) == inspect_row(old, ref)
                else:
                    current["prior_polarity", mode, k] = old
        for r in archived(prefix + "-fullpass.csv"):
            if r["arm"] == "proof":
                current["previous", r["mode"], key(r)] = r
        for (arm, mode, k), r in current.items():
            graph, grammar, flip, subject = k
            a = ARMS.index(arm)
            m = ["given", "free"].index(mode)
            value = inspect_row(r, ref)
            if mode == "free" and arm in ("combined", "handoff", "polarity"):
                base = "native" if arm == "polarity" else "traversal"
                source = current[base, mode, k]
                assert r["text"] == source["text"]
                assert value[1::2] == inspect_row(source, ref)[1::2]
            scores[j, m, a, graph, GRAMMARS.index(grammar), flip, subject] = value
    assert scores.min() >= 0
    assert np.all((scores[:, 1, ..., 1] == 0) | (scores[:, 0, ..., 0] == scores[:, 1, ..., 0]))
    assert np.array_equal(scores[:, 0, ARMS.index("handoff")], scores[:, 0, ARMS.index("polarity")])
    save("selections", chosen)
    return scores


def report(seeds=SEEDS):
    scores = collect(seeds)
    summary, contrasts, transitions = [], [], []
    rng = np.random.default_rng(1701)
    draws = rng.integers(64, size=(10000, 64))
    for group, span in [("held", slice(4)), ("familiar", slice(4, 6))] + [
        (g, slice(i, i + 1)) for i, g in enumerate(GRAMMARS)
    ]:
        for m, mode in enumerate(("given", "free")):
            graph = {}
            for a, arm in enumerate(ARMS):
                x = scores[:, m, a, :, span]
                graph[arm] = bygraph(x)
                for j, seed in enumerate([*seeds, "all"]):
                    g = graph[arm] if seed == "all" else graph[arm][j : j + 1]
                    summary.append(
                        dict(
                            group=group,
                            mode=mode,
                            arm=arm,
                            seed=seed,
                            n=g.shape[0] * 64 * x.shape[2] * 4,
                            **dict(zip(METRICS, g.mean(axis=(0, 1)))),
                        )
                    )
            if group != "held":
                continue
            for a, b in PAIRS + [("interaction", "factorial")]:
                diff = (
                    (graph["combined"] - graph["traversal"] - graph["polarity"] + graph["native"])
                    if a == "interaction"
                    else graph[a] - graph[b]
                )
                for metric, delta in zip(METRICS, diff.mean(axis=0).T):
                    low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                    contrasts.append(
                        dict(
                            mode=mode,
                            arm=a,
                            base=b,
                            metric=metric,
                            delta=delta.mean(),
                            low=low,
                            high=high,
                        )
                    )
    for new, old in PAIRS:
        x, y = (scores[:, 1, ARMS.index(t), :, :4] for t in (new, old))
        for k, metric in enumerate(["answer", "trace", "joint"]):
            delta = x[..., k] - y[..., k]
            transitions.append(
                dict(
                    arm=new,
                    base=old,
                    metric=metric,
                    fixed=int((delta > 0).sum()),
                    broke=int((delta < 0).sum()),
                )
            )
    save("summary", summary)
    save("contrasts", contrasts)
    save("transitions", transitions)


if __name__ == "__main__":
    report()
