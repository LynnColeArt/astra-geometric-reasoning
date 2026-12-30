"""Audit matched proposals, weights, and graph-paired outcomes."""

import csv
import json
import struct
from pathlib import Path
import numpy as np
from four_score import audit, key, GRAMMARS, SEEDS
from full_check import frozen
from full_score import METRICS, bygraph

ROOT = Path("tokens")
ARMS = [
    "period",
    "answer",
    "deduction",
    "terminal",
    "continuous",
    "offset_only",
    "opposite",
    "feedback",
]
GROUPS = [("held", slice(4)), ("familiar", slice(4, 6))] + [
    (g, slice(i, i + 1)) for i, g in enumerate(GRAMMARS)
]


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def check(seed):
    name = "BTR-" + seed
    for stage in ["train", "eval"]:
        assert frozen(ROOT / (stage + ".log"))[name] == frozen(Path("split/eval.log"))[name]
    curve = list(read(ROOT / (name + "-tokens-curve.csv")))
    for arm in ARMS[:5]:
        data = [r for r in curve if r["arm"] == arm]
        assert [int(r["epoch"]) for r in data] == list(range(13))
        best = min(data, key=lambda r: float(r["dev_loss"]))
        assert int(best["best"]) == 1
        with (ROOT / f"{name}-{arm}-token.safetensors").open("rb") as f:
            spec = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            raw = np.frombuffer(f.read(), "<f4")
        n = 4096 + 768 * (arm != "period")
        assert len(raw) == n and np.isfinite(raw).all()
        assert all(s["dtype"] == "F32" for s in spec.values())
        if arm != "period":
            assert spec["offset"]["shape"] == [768]
        yield dict(seed=seed, parameters=n, **best)


def collect(seeds):
    ref = audit()
    selected = []
    x = np.full((len(seeds), 2, len(ARMS), 64, 6, 2, 2, 4), -1, dtype=np.int8)
    for j, seed in enumerate(seeds):
        selected.extend(check(seed))
        name = "BTR-" + seed
        proposals = {
            (key(r), r["mode"]): r for r in read(Path("isolation") / (name + "-isolate.csv"))
        }
        for r in read(ROOT / (name + "-tokens.csv")):
            k = key(r)
            g, t, b, c = k
            mode = r["mode"]
            arm = r["arm"]
            gold = ref[k]["gold"]
            assert gold == int(r["gold"])
            idx = j, ["given", "free"].index(mode), ARMS.index(arm), g, GRAMMARS.index(t), b, c
            assert x[idx][0] == -1
            valid = bool(r["gap"])
            trace = int(r["exact"])
            if arm != "feedback":
                old = proposals[k, mode]
                assert old["ids"] == r["ids"] and old["trace"] == r["exact"] and valid
            else:
                assert mode == "free" and trace == int(
                    valid and r["ids"] == proposals[k, "given"]["ids"]
                )
            if valid:
                assert np.isfinite(float(r["gap"]))
            hit = valid and (float(r["gap"]) > 0) == bool(gold)
            x[idx] = hit, trace, hit and trace, valid
    assert x[:, 0, :-1].min() >= 0 and x[:, 1].min() >= 0 and x[:, 0, -1].max() == -1
    save("selection", selected)
    return x


def report(seeds=SEEDS):
    x = collect(seeds)
    changes = []
    for j, seed in enumerate(seeds):
        for m, mode in enumerate(("given", "free")):
            for a, b in [
                ("terminal", "period"),
                ("terminal", "answer"),
                ("terminal", "deduction"),
                ("continuous", "period"),
                ("continuous", "opposite"),
                ("continuous", "offset_only"),
                ("feedback", "deduction"),
            ]:
                if mode == "given" and a == "feedback":
                    continue
                diff = x[j, m, ARMS.index(a), :, :4] - x[j, m, ARMS.index(b), :, :4]
                for i, metric in enumerate(METRICS[:3]):
                    z = diff[..., i]
                    changes.append(
                        dict(
                            seed=seed,
                            mode=mode,
                            arm=a,
                            base=b,
                            metric=metric,
                            fixed=(z > 0).sum(),
                            broke=(z < 0).sum(),
                        )
                    )
    save("changes", changes)
    summary = []
    contrasts = []
    rng = np.random.default_rng(1701)
    draws = rng.multinomial(64, [1 / 64] * 64, size=10000) / 64
    for group, span in GROUPS:
        for m, mode in enumerate(["given", "free"]):
            graphs = {}
            for a, arm in enumerate(ARMS):
                if not m and arm == "feedback":
                    continue
                z = bygraph(x[:, m, a, :, span])
                graphs[arm] = z
                for j, seed in enumerate([*seeds, "all"]):
                    v = z.mean(0) if seed == "all" else z[j]
                    summary.append(
                        dict(
                            group=group,
                            mode=mode,
                            arm=arm,
                            seed=seed,
                            **dict(zip(METRICS, v.mean(0))),
                        )
                    )
            if group != "held":
                continue
            for a in graphs:
                for b in graphs:
                    if a == b:
                        continue
                    d = (graphs[a] - graphs[b]).mean(0)
                    lo, hi = np.quantile(draws @ d, [0.025, 0.975], axis=0)
                    for metric, delta, lwr, upr in zip(METRICS, d.mean(0), lo, hi):
                        contrasts.append(
                            dict(
                                mode=mode,
                                arm=a,
                                base=b,
                                metric=metric,
                                delta=delta,
                                low=lwr,
                                high=upr,
                            )
                        )
    save("summary", summary)
    save("contrasts", contrasts)


if __name__ == "__main__":
    report()
