"""Validate replay, score projection interventions and pair contrasts by graph."""

import csv
from pathlib import Path
import numpy as np
from four_score import key, audit, GRAMMARS, SEEDS
from full_check import frozen
from split_score import records

ROOT = Path("isolation")
MASKS = ["".join(s for i, s in enumerate("QKVO") if n >> i & 1) or "-" for n in range(16)]
TESTS = ["retain", "literal", "replay"]


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def collect():
    ref = audit()
    correct = np.full((3, 2, 64, 6, 2, 2, 3, 16), -1, dtype=np.int8)
    exact = np.full(correct.shape[:6], -1, dtype=np.int8)
    checks = []
    differences = []
    for j, seed in enumerate(SEEDS):
        name = "BTR-" + seed
        assert frozen(ROOT / "isolate.log")[name] == frozen(Path("split/eval.log"))[name]
        old = {(key(r), r["mode"], r["arm"]): r for r in records(name + "-split.csv")}
        diffs = {k: [] for k in ["combined", "handoff", "traversal"]}
        with (ROOT / (name + "-isolate.csv")).open() as f:
            for r in csv.DictReader(f):
                k = key(r)
                g, a, b, c = k
                mode = r["mode"]
                idx = (j, ["given", "free"].index(mode), g, GRAMMARS.index(a), b, c)
                assert exact[idx] == -1 and int(r["gold"]) == ref[k]["gold"]
                source = old[k, mode, "traversal"]
                assert source["trace"] == r["trace"]
                exact[idx] = int(r["trace"])
                gaps = np.array([[float(r[t + "_" + m] or "nan") for m in MASKS] for t in TESTS])
                if not source["gap"]:
                    assert np.isnan(gaps).all()
                    correct[idx] = 0
                    continue
                assert np.isfinite(gaps).all() and gaps[0, 0] == gaps[1, 0]
                correct[idx] = (gaps > 0) == bool(int(r["gold"]))
                if mode == "free" and idx[3] < 4 and (gaps[0, 15] > 0) != (gaps[2, 15] > 0):
                    differences.append(
                        dict(
                            seed=seed,
                            graph=g,
                            grammar=a,
                            flip=b,
                            subject=c,
                            gold=r["gold"],
                            trace=r["trace"],
                            local_gap=gaps[0, 15],
                            handoff_gap=gaps[2, 15],
                        )
                    )
                for arm, z in [
                    ("combined", gaps[0, 0]),
                    ("handoff", gaps[2, 15]),
                    ("traversal", float(r["traversal"])),
                ]:
                    v = float(old[k, mode, arm]["gap"])
                    diffs[arm].append((abs(z - v), int((v > 0) != (z > 0))))
        for arm, d in diffs.items():
            checks.append(
                dict(
                    seed=seed,
                    arm=arm,
                    n=len(d),
                    max_gap_error=max(x for x, y in d),
                    changed=sum(y for x, y in d),
                )
            )
    save("checks", checks)
    if differences:
        save("disagreements", differences)
    assert correct.min() >= 0 and exact.min() >= 0
    assert all(x["changed"] == 0 for x in checks)
    return correct, exact


def report():
    y, e = collect()
    table = []
    comparisons = []
    draws = np.random.default_rng(1701).integers(64, size=(10000, 64))
    for im, mode in enumerate(["given", "free"]):
        for group, sl in [("held", slice(4)), ("familiar", slice(4, 6))] + [
            (a, slice(i, i + 1)) for i, a in enumerate(GRAMMARS)
        ]:
            x = y[:, im, :, sl]
            joint = x * e[:, im, :, sl, ..., None, None]
            scores = np.stack(
                [
                    x.mean((2, 3, 4)),
                    joint.mean((2, 3, 4)),
                    x.min(3).mean((2, 3)),
                    x.min((3, 4)).mean(2),
                ],
                -1,
            )
            for j, seed in enumerate([*SEEDS, "all"]):
                z = scores.mean(0) if seed == "all" else scores[j]
                for test_index, t in enumerate(TESTS):
                    for n, m in enumerate(MASKS):
                        table.append(
                            dict(
                                group=group,
                                mode=mode,
                                seed=seed,
                                test=t,
                                restore=m,
                                **dict(
                                    zip(
                                        ["answer", "joint", "pair", "quartet"],
                                        z[:, test_index, n].mean(0),
                                    )
                                ),
                            )
                        )
                if group != "held":
                    continue
                for n, m in enumerate(MASKS):
                    for comp, d in [
                        ("vs_shared", z[:, 0, n] - z[:, 0, 0]),
                        ("vs_handoff", z[:, 0, n] - z[:, 2, 15]),
                        ("prefix_replay", z[:, 2, n] - z[:, 0, n]),
                    ]:
                        comparisons.append((mode, seed, comp, m, d))
                for i, s in enumerate("QKVO"):
                    d = (
                        z[:, 0, np.arange(16) & (1 << i) != 0]
                        - z[:, 0, np.arange(16) & (1 << i) == 0]
                    )
                    comparisons.append((mode, seed, "marginal", s, d.mean(1)))
    save("summary", table)
    intervals = []
    counts = np.stack([np.bincount(v, minlength=64) for v in draws]) / 64
    for mode, seed, comp, m, d in comparisons:
        ci = np.quantile(counts @ d[:, :2], [0.025, 0.975], axis=0)
        for i, k in enumerate(["answer", "joint"]):
            intervals.append(
                dict(
                    mode=mode,
                    seed=seed,
                    contrast=comp,
                    restore=m,
                    metric=k,
                    delta=d[:, i].mean(),
                    low=ci[0, i],
                    high=ci[1, i],
                )
            )
    save("contrasts", intervals)


if __name__ == "__main__":
    report()
