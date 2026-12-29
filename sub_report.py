"""Audit and summarize paired circuit replacements. No CUDA dependencies."""

import csv
import gzip
import json
import random
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from common import rows
from score import interval

SEEDS = ("1701", "6019", "23887")
SAMPLES = [
    ("BTR", "primary", 128),
    ("BTR", "depth", 128),
    ("BTR", "language", 64),
    ("TR", "primary", 64),
]
OUT = Path("substitution")


def reference(folder):
    """Record the sampled prompts and independently archived unedited predictions."""
    manifest = json.loads(Path("binding/manifest.json").read_text())
    records = {}
    for arm, split, size in SAMPLES:
        path = folder / (split + ".jsonl")
        assert sha256(path.read_bytes()).hexdigest() == manifest[split]["sha256"]
        data = list(rows(path))
        indices = random.Random(1701).sample(range(len(data) // 4), size)
        for i in indices:
            for r in data[4 * i : 4 * i + 4]:
                records.setdefault((r["group"], r["variant"]), dict(r, baseline={}, arms=[]))[
                    "arms"
                ].append(arm)
    for arm in ("BTR", "TR"):
        for seed in SEEDS:
            name = arm + "-" + seed
            for r in rows(folder / name / "predictions.jsonl"):
                k = r["group"], r["variant"]
                if k in records:
                    q = records[k]
                    assert sha256(q["prompt"].encode()).hexdigest() == r["prompt_hash"]
                    q["baseline"][name] = [r["generated"], r["pred"]]
    (OUT / "reference.json.gz").write_bytes(
        gzip.compress(json.dumps(list(records.values())).encode(), mtime=0)
    )


def save(name, data):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def audit(arm, split, n, ref):
    scores = defaultdict(list)
    prior_diff = 0
    for seed in SEEDS:
        name = arm + "-" + seed
        groups = defaultdict(dict)
        with (OUT / f"{name}-{split}.csv").open() as f:
            for r in csv.DictReader(f):
                k = (r["group"], int(r["variant"]))
                q = ref[k]
                assert q["split"] == split and q["template"] == r["template"]

                def steps(row):
                    return row["proof"][int(arm == "TR") : -1]

                true = steps(q)
                alt = steps(ref[k[0], k[1] ^ 1])
                if r["task"] == "T":
                    alt = true[:1] + alt[1:]

                def render(words):
                    return " " + ". ".join(words) + ". Answer"

                text = r["generated"]
                correct = r["pred"] == q["gold"]
                invalid = not r["pred"]
                assert int(r["answer"]) == correct and int(r["invalid"]) == invalid
                # A token-exact match must also agree after decoding.
                assert not int(r["trace"]) or text == render(true)
                assert not int(r["alternate"]) or text == render(alt)
                if r["mode"] == "native":
                    old, answer = q["baseline"][name]
                    prior_diff += old != text.removesuffix(" Answer") or answer != (
                        r["pred"] or "invalid"
                    )
                group = groups[r["task"], r["mode"]]
                assert k not in group
                group[k] = [
                    int(r[t]) for t in ("first", "trace", "alternate", "answer", "invalid", "calls")
                ]
                group[k].extend([correct and int(r["trace"]), int(r["calls"]) > 0])
        modes = ["block", "first", "foil", "random"] + (["zero"] if arm == "BTR" else [])
        assert set(groups) == {("B", "native")} | {(t, m) for t in "BT" for m in modes}
        keys = sorted(groups["B", "native"])
        assert len(keys) == 4 * n and len({g for g, v in keys}) == n
        assert keys == sorted(k for k in ref if ref[k]["split"] == split and arm in ref[k]["arms"])
        for tag, group in groups.items():
            assert keys == sorted(group)
            scores[tag].append(np.array([group[k] for k in keys], float))
    return scores, [ref[k]["template"] for k in keys], prior_diff


def report():
    ref = {
        (r["group"], r["variant"]): r
        for r in json.loads(gzip.decompress((OUT / "reference.json.gz").read_bytes()))
    }
    summary, paired = [], []
    for arm, split, n in SAMPLES:
        scores, templates, changes = audit(arm, split, n, ref)
        print(arm, split, "native differences from archive", changes)
        for (task, mode), runs in scores.items():
            for seed, x in zip((*SEEDS, "all"), [*runs, np.concatenate(runs)]):
                rates = dict(
                    zip(
                        "first trace alternate answer invalid calls joint triggered".split(),
                        x.mean(0),
                    )
                )
                summary.append(
                    dict(
                        arm=arm,
                        split=split,
                        task=task,
                        mode=mode,
                        seed=seed,
                        n=len(x),
                        quartet=x[:, 6].reshape(-1, 4).min(1).mean(),
                        **rates,
                    )
                )
        for task in "BT":
            x = np.array(scores[task, "first"])
            for comparator in ("native", "block", "random"):
                y = np.array(scores["B" if comparator == "native" else task, comparator])
                for metric, i in [("trace", 1), ("answer", 3), ("joint", 6)]:
                    delta = x[:, :, i] - y[:, :, i]
                    lo, hi = interval(delta.mean(0), templates)
                    paired.append(
                        dict(
                            arm=arm,
                            split=split,
                            task=task,
                            against=comparator,
                            metric=metric,
                            delta=delta.mean(),
                            low=lo,
                            high=hi,
                            gained=int((delta > 0).sum()),
                            lost=int((delta < 0).sum()),
                        )
                    )
        save("summary", summary)
        save("paired", paired)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        reference(Path(sys.argv[1]))
    report()
