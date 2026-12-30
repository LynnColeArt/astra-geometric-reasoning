"""Replay audit and graph-paired scope comparisons. No checkpoints required."""

from pathlib import Path
import csv
import numpy as np
from four_score import audit, read, key, SEEDS, GRAMMARS, HELD

ROOT = Path("fullpass")
ARMS = ["native", "both", "global", "full_local", "full", "proof_local", "proof"]
METRICS = ["answer", "trace", "joint", "valid", "flip_pair", "quartet"]
COMPARISONS = [
    ("full", "both"),
    ("proof", "both"),
    ("proof", "full"),
    ("full", "global"),
    ("full", "full_local"),
    ("full_local", "both"),
    ("proof", "proof_local"),
    ("proof_local", "both"),
    ("global", "both"),
    ("both", "native"),
    ("full", "native"),
    ("proof", "native"),
]


def records(filename):
    with (ROOT / filename).open() as f:
        return list(csv.DictReader(f))


def save(name, items):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def inspect_row(r, ref):
    q = ref[key(r)]
    assert int(r["gold"]) == q["gold"]
    valid = r["gap"] != ""
    if valid:
        assert np.isfinite(float(r["gap"]))
    hit = valid and (float(r["gap"]) > 0) == bool(q["gold"])
    exact = int(r["trace"])
    if r["mode"] == "free" and exact:
        assert valid and r["text"] == " " + ". ".join(q["proof"]) + "."
    return hit, exact, hit and exact, valid


def collect(seeds):
    ref = audit()
    scores = np.full((len(seeds), 2, len(ARMS), 64, len(GRAMMARS), 2, 2, 4), -1, dtype=np.int8)
    selections = []
    changes = []
    for j, seed in enumerate(seeds):
        prefix = f"BTR-{seed}"
        for objective in ("full", "proof"):
            curve = records(f"{prefix}-{objective}-curve.csv")
            assert [int(r["epoch"]) for r in curve] == list(range(13))
            best = min(curve, key=lambda r: float(r["dev_loss"]))
            selections.append(dict(seed=seed, objective=objective, **best))
        archive = {
            (r["arm"], r["mode"], key(r)): r
            for r in read(prefix + "-held")
            if r["arm"] in ("native", "both", "global")
        }
        seen = {}
        for r in records(prefix + "-fullpass.csv"):
            identity = (r["arm"], r["mode"], key(r))
            assert identity not in seen
            seen[identity] = r
            if r["arm"] in ("native", "both"):
                prev = archive[identity]
                assert r["text"] == prev["text"] and inspect_row(r, ref) == inspect_row(prev, ref)
        seen.update({k: v for k, v in archive.items() if k[0] == "global"})
        for (arm, mode, k), r in seen.items():
            graph, grammar, flip, subject = k
            m = ("given", "free").index(mode)
            value = inspect_row(r, ref)
            if mode == "free" and arm in ("both", "full_local", "proof_local"):
                assert r["text"] == seen["native", mode, k]["text"]
            scores[j, m, ARMS.index(arm), graph, GRAMMARS.index(grammar), flip, subject] = value
        for arm, base in [
            ("full", "both"),
            ("proof", "both"),
            ("proof", "full"),
            ("full", "global"),
        ]:
            for k, q in ref.items():
                if k[1] not in HELD:
                    continue
                new, old = (seen[t, "free", k] for t in (arm, base))
                now, prior = (inspect_row(r, ref) for r in (new, old))
                changes.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        base=base,
                        graph=k[0],
                        grammar=k[1],
                        flip=k[2],
                        subject=k[3],
                        changed=int(new["text"] != old["text"]),
                        old_trace=prior[1],
                        new_trace=now[1],
                        old_answer=int(prior[0]),
                        new_answer=int(now[0]),
                    )
                )
    assert scores.min() >= 0
    assert np.all((scores[:, 1, ..., 1] == 0) | (scores[:, 0, ..., 0] == scores[:, 1, ..., 0]))
    save("selections", selections)
    save("transitions", changes)
    grouped = []
    for a, b in sorted({(r["arm"], r["base"]) for r in changes}):
        for kind in ("same", "repaired", "broken", "different_inexact"):

            def classify(r):
                if not r["changed"]:
                    return "same"
                if r["old_trace"] == r["new_trace"]:
                    return "different_inexact"
                return "repaired" if r["new_trace"] else "broken"

            batch = [r for r in changes if r["arm"] == a and r["base"] == b and classify(r) == kind]
            grouped.append(
                dict(
                    arm=a,
                    base=b,
                    proof_change=kind,
                    n=len(batch),
                    answer_fixed=sum(r["new_answer"] > r["old_answer"] for r in batch),
                    answer_broken=sum(r["new_answer"] < r["old_answer"] for r in batch),
                )
            )
    save("change_counts", grouped)
    return scores


def bygraph(x):
    # seed, graph, construction, flip, name, metric. Keep graphs paired.
    basic = x.mean(axis=(2, 3, 4))
    ok = x[..., 0]
    pairs = ok.min(axis=3).mean(axis=(2, 3))
    quartet = ok.min(axis=(3, 4)).mean(2)
    return np.concatenate([basic, pairs[..., None], quartet[..., None]], axis=2)


def report(seeds=SEEDS):
    x = collect(seeds)
    draws = np.random.default_rng(1701).integers(64, size=(10000, 64))
    table, contrasts = [], []
    for group, span in [("held", slice(4)), ("familiar", slice(4, 6))] + [
        (g, slice(i, i + 1)) for i, g in enumerate(GRAMMARS)
    ]:
        for m, mode in enumerate(("given", "free")):
            rates = {}
            for a, arm in enumerate(ARMS):
                batch = x[:, m, a, :, span]
                rates[arm] = bygraph(batch)
                for j, seed in enumerate([*seeds, "all"]):
                    rates_j = rates[arm][j : j + 1] if seed != "all" else rates[arm]
                    summary = dict(zip(METRICS, rates_j.mean(axis=(0, 1))))
                    table.append(
                        dict(
                            group=group,
                            mode=mode,
                            arm=arm,
                            seed=seed,
                            n=rates_j.shape[0] * 64 * batch.shape[2] * 4,
                            **summary,
                        )
                    )
            if group != "held":
                continue
            for arm, base in COMPARISONS:
                delta = (rates[arm] - rates[base]).mean(axis=0)
                for k, metric in enumerate(METRICS):
                    if mode == "given" and metric in ("trace", "joint"):
                        continue
                    diff = delta[:, k]
                    lo, hi = np.quantile(diff[draws].mean(1), [0.025, 0.975])
                    contrasts.append(
                        dict(
                            mode=mode,
                            arm=arm,
                            base=base,
                            metric=metric,
                            delta=diff.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    save("summary", table)
    save("contrasts", contrasts)


if __name__ == "__main__":
    report()
