"""Validate against frozen generation records. Analyze only matched terminal decisions."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from score import interval

DIR = Path("terminal")
PREV = Path("substitution")
SEEDS = ("1701", "6019", "23887")
SAMPLES = [
    ("BTR", "language", 64),
    ("BTR", "primary", 128),
    ("BTR", "depth", 128),
    ("TR", "primary", 64),
]
METHODS = [
    "pred",
    "sixroute",
    "allroute",
    "polarity",
    "joint",
    "sixfoil",
    "sixblock",
    "allfoil",
    "allblock",
    "lateroute",
    "latefoil",
    "lateblock",
]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, lines):
    with (DIR / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(lines)


def decision(r, m):
    if not r["pick"] and m not in ("pred", "replay"):
        return ""
    if not r[m]:
        return ""
    return r[m] if m in ("pred", "polarity", "joint") else str(float(r[m]) > 0)


def verify(ref, arm, split, n):
    data = []
    for seed in SEEDS:
        name = f"{arm}-{seed}-{split}"
        old = [r for r in read(PREV / (name + ".csv")) if r["task"] == "T" and r["mode"] == "first"]
        new = read(DIR / (name + "-terminal.csv"))
        assert len(old) == len(new) == 4 * n
        for a, r in zip(old, new, strict=True):
            assert all(a[k] == r[k] for k in ("group", "variant", "calls", "generated", "pred"))
            q = ref[r["group"], int(r["variant"])]
            assert all(r[k] + "." in q["prompt"] for k in ("rule0", "rule1"))
            r.update(seed=seed, template=q["template"], gold=q["gold"], exact=int(a["trace"]))
            if r["pred"]:
                assert decision(r, "replay") == r["pred"]
            if r["pick"]:
                assert decision(r, "check") == r["pred"]
                assert abs(float(r["check"]) - float(r["replay"])) < 0.01
            if r["exact"]:
                assert r["pick"] and r["joint"] == r["gold"]
            data.append(r)
    return data


def summarize(samples):
    with gzip.open(PREV / "reference.json.gz") as f:
        ref = {(q["group"], q["variant"]): q for q in json.load(f)}
    summary, paired, heads = [], [], []
    for arm, split, n in samples:
        data = verify(ref, arm, split, n)
        ex = [r for r in data if r["exact"]]
        for subset, group in [
            ("total", data),
            ("matched", [r for r in data if r["pick"]]),
            ("exact", ex),
            ("wrong", [r for r in ex if r["pred"] != r["gold"]]),
            ("positive", [r for r in ex if r["gold"] == "True"]),
            ("negative", [r for r in ex if r["gold"] == "False"]),
        ] + [(s, [r for r in ex if r["seed"] == s]) for s in SEEDS]:
            if not group:
                continue
            info = dict(arm=arm, split=split, subset=subset, n=len(group))
            summary.append(
                dict(
                    **info,
                    **{m: sum(decision(r, m) == r["gold"] for r in group) for m in METHODS},
                    agree=sum(r["proxy"] == r["pick"] and bool(r["pick"]) for r in group),
                    valid=sum(bool(r["pred"]) for r in group),
                )
            )
            if subset == "exact":
                for h in [k for k in group[0] if k.startswith("h")]:
                    heads.append(
                        dict(
                            **info,
                            head=h,
                            correct=sum(str(int(float(r[h]) > 0)) == r["pick"] for r in group),
                        )
                    )
                for m in METHODS[1:]:
                    diff = np.array(
                        [
                            int(decision(r, m) == r["gold"]) - int(r["pred"] == r["gold"])
                            for r in group
                        ]
                    )
                    lo, hi = interval(diff, [r["template"] for r in group])
                    paired.append(
                        dict(
                            **info,
                            mode=m,
                            gain=int((diff > 0).sum()),
                            loss=int((diff < 0).sum()),
                            delta=diff.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        print(arm, split, len(data), "verified")
    write("scores", summary)
    write("contrasts", paired)
    write("heads", heads)


if __name__ == "__main__":
    summarize(SAMPLES)
