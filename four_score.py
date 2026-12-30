"""Score held-out grammar experiments from saved records with paired graph resampling."""

import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path("adapter")
SEEDS = ("1701", "6019", "23887")
HELD = ["conditional", "relative", "property_first", "exception"]
GRAMMARS = HELD + ["canonical", "each"]
ARMS = ["native", "output", "routing", "content", "both", "control", "wide", "global"]


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def key(r):
    return (int(r["graph"]), r["grammar"], int(r["flip"]), int(r["subject"]))


def audit():
    all_text = set()
    for line in (ROOT / "data.log").read_text().splitlines():
        split, n, digest = line.split()
        raw = (ROOT / ("adapt-" + split + ".jsonl")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        data = [json.loads(s) for s in raw.splitlines()]
        assert len(data) == int(n)
        for r in data:
            if split != "test":
                assert r["grammar"] not in HELD
            assert r["prompt"] not in all_text
            all_text.add(r["prompt"])
        if split == "test":
            ref = {key(r): r for r in data}
    assert len(ref) == 1536
    for (i, g, f, s), r in ref.items():
        pair = ref[i, g, 1 - f, s]
        assert r["gold"] != pair["gold"] and r["proof"] == pair["proof"]
        assert r["gold"] != ref[i, g, f, 1 - s]["gold"]
    return ref


def report(seeds=SEEDS):
    ref = audit()
    # axes: seed, evaluation mode, arm, graph, grammar, flip, subject, metric
    scores = np.full((len(seeds), 2, len(ARMS), 64, 6, 2, 2, 4), -1, dtype=np.int8)
    selections = []
    for j, seed in enumerate(seeds):
        curves = read(f"BTR-{seed}-curve")
        for arm in ARMS[1:-1]:
            options = [r for r in curves if r["arm"] == arm]
            assert len(options) == 13
            selections.append(dict(seed=seed, **min(options, key=lambda r: float(r["dev_loss"]))))
        generated = {}
        for r in read(f"BTR-{seed}-held"):
            i, g, f, s = key(r)
            q = ref[i, g, f, s]
            assert q["gold"] == int(r["gold"])
            arm = r["arm"]
            mode = int(r["mode"] == "free")
            valid = r["gap"] != ""
            if valid:
                assert np.isfinite(float(r["gap"]))
            correct = valid and (float(r["gap"]) > 0) == bool(q["gold"])
            exact = int(r["trace"])
            if mode:
                if exact:
                    assert valid and r["text"] == " " + ". ".join(q["proof"]) + "."
                if arm != "global":
                    val = (exact, r["text"], valid)
                    assert generated.setdefault(key(r), val) == val
            dest = scores[j, mode, ARMS.index(arm), i, GRAMMARS.index(g), f, s]
            assert dest[0] < 0
            dest[:] = [correct, exact, correct and exact, valid]
    assert scores.min() >= 0
    assert np.all((scores[:, 1, ..., 1] == 0) | (scores[:, 0, ..., 0] == scores[:, 1, ..., 0]))
    summaries = []
    for group, index in [("held", slice(4)), ("familiar", slice(4, 6))] + [
        (g, slice(i, i + 1)) for i, g in enumerate(GRAMMARS)
    ]:
        for j, seed in enumerate([*seeds, "all"]):
            for m, mode in enumerate(("given", "free")):
                for a, arm in enumerate(ARMS):
                    x = (
                        scores[j : j + 1, m, a, :, index]
                        if seed != "all"
                        else scores[:, m, a, :, index]
                    )
                    answer, trace, joint, valid = x.mean(axis=(0, 1, 2, 3, 4))
                    hits = x[..., 0]
                    summaries.append(
                        dict(
                            group=group,
                            seed=seed,
                            mode=mode,
                            arm=arm,
                            n=hits.size,
                            accuracy=answer,
                            trace=trace,
                            joint=joint,
                            valid=valid,
                            flip_pair=hits.min(axis=-2).mean(),
                            quartet=hits.min(axis=(-1, -2)).mean(),
                        )
                    )
    draws = np.random.default_rng(1701).integers(64, size=(10000, 64))
    comparisons = []
    for m, mode in enumerate(("given", "free")):
        for name, base in [(a, "native") for a in ARMS[1:]] + [
            ("both", "control"),
            ("both", "routing"),
            ("both", "content"),
            ("both", "output"),
            ("wide", "both"),
            ("global", "both"),
        ]:
            for metric, idx in [("accuracy", 0), ("joint", 2)]:

                def sample(arm):
                    return scores[:, m, ARMS.index(arm), :, :4, :, :, idx]

                delta = sample(name) - sample(base)
                bygraph = delta.mean(axis=(0, 2, 3, 4))
                lo, hi = np.quantile(bygraph[draws].mean(1), [0.025, 0.975])
                comparisons.append(
                    dict(
                        mode=mode,
                        metric=metric,
                        arm=name,
                        base=base,
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                        fixed=int((delta > 0).sum()),
                        broke=int((delta < 0).sum()),
                    )
                )
    save("summary", summaries)
    save("contrasts", comparisons)
    save("selected", selections)


if __name__ == "__main__":
    report()
