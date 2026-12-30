"""Matched graph bootstrap, depth diagnostics and teacher-forced gate checks."""

import csv
from pathlib import Path
import json
import struct
import numpy as np
from token_score import read, GROUPS, GRAMMARS, key, SEEDS, audit, frozen, bygraph, METRICS

ROOT = Path("dual")
ARMS = ("shared", "isolated")
MODES = ("given", "matched", "direct", "preview")
MASKS = ("none", "deduction", "terminal", "both")
KINDS = MODES[2:]
EXTRA = ["depth_correct", "early", "late", "missing", "right_depth_wrong_proof"]


def save(name, rows):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check(name):
    for stage in ["train", "eval"]:
        assert frozen(ROOT / (stage + ".log"))[name] == frozen(Path("split/eval.log"))[name]
    curves = list(read(ROOT / (name + "-dual-curve.csv")))
    for arm in ARMS:
        for task in ("verdict", *KINDS):
            rows = [r for r in curves if r["arm"] == arm and r["task"] == task]
            assert [int(r["epoch"]) for r in rows] == list(range(13))
            best = min(rows, key=lambda r: float(r["loss"]))
            assert int(best["best"]) == 1
            suffix = "dual" if task == "verdict" else task
            with (ROOT / f"{name}-{arm}-{suffix}.safetensors").open("rb") as f:
                spec = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                raw = np.frombuffer(f.read(), "<f4")
            assert all(s["dtype"] == "F32" for s in spec.values()) and np.isfinite(raw).all()
            assert len(raw) == (5632 if task == "verdict" else 769)
            if task == "verdict":
                assert spec["t"]["shape"] == spec["d"]["shape"] == [768]
                u, v = [
                    raw[s["data_offsets"][0] // 4 : s["data_offsets"][1] // 4]
                    for s in (spec["d"], spec["t"])
                ]
                assert not np.array_equal(u, v)
            yield dict(name=name, **best)


def collect(seeds):
    ref = audit()
    dims = (len(seeds), 64, 6, 2, 2)
    x = np.full((2, 4, 4, *dims, 4), -1, dtype=np.int8)
    depth = np.full((2, 4, *dims, 5), -1, dtype=np.int8)
    prev = np.full((*dims, 4), -1, dtype=np.int8)
    gates = np.zeros((2, 2, *dims, 6), dtype=np.int16)
    selections = []
    for j, seed in enumerate(seeds):
        name = "BTR-" + seed
        selections.extend(check(name))
        originals = {
            (key(r), r["mode"]): r for r in read(Path("isolation") / (name + "-isolate.csv"))
        }

        def idx(k):
            g, t, b, c = k
            return j, g, GRAMMARS.index(t), b, c

        for r in read(Path("tokens") / (name + "-tokens.csv")):
            if r["arm"] == "terminal" and r["mode"] == "free":
                ok = (float(r["gap"]) > 0) == bool(int(r["gold"]))
                exact = int(r["exact"])
                prev[idx(key(r))] = ok, exact, ok and exact, 1
        for r in read(ROOT / (name + "-dual.csv")):
            k = key(r)
            a = ARMS.index(r["arm"])
            m = MODES.index(r["mode"])
            pos = idx(k)
            valid = int(r["valid"])
            path = json.loads(r["ids"])
            gold = ref[k]["gold"]
            assert gold == int(r["gold"])
            target = json.loads(originals[k, "given"]["ids"])
            exact = valid and path == target
            assert int(exact) == int(r["exact"])
            if m < 2:
                assert valid and r["ids"] == originals[k, ("given", "free")[m]]["ids"]
            else:
                assert len(path) <= 32 and 23998 not in path  # GPT-2 Answer
                stop = json.loads(r[r["mode"]])
                assert len(stop) == path.count(13)
                assert not any(v > 0 for v in stop[:-1])
                assert (bool(stop) and stop[-1] > 0) == bool(valid)
                assert (valid and path[-1] == 13) or (not valid and len(path) == 32)
            d = len(ref[k]["proof"])
            if m == 0:
                for h, kind in enumerate(KINDS):
                    z = np.array(json.loads(r[kind]))
                    assert len(z) == d and np.isfinite(z).all()
                    fp = int((z[:-1] > 0).sum())
                    tp = int(z[-1] > 0)
                    gates[a, h, *pos] = d, d - 1 - fp + tp, fp, tp, int(not fp and tp), 1
            n = path.count(13)
            depth[a, m, *pos] = (
                valid and n == d,
                valid and n < d,
                valid and n > d,
                not valid,
                valid and n == d and not exact,
            )
            for mi, mask in enumerate(MASKS):
                gap = r[mask]
                assert bool(gap) == bool(valid)
                if valid:
                    assert np.isfinite(float(gap))
                hit = valid and (float(gap) > 0) == bool(gold)
                assert x[a, m, mi, *pos, 0] == -1
                x[a, m, mi, *pos] = hit, exact, hit and exact, valid
    assert x.min() >= 0 and depth.min() >= 0 and prev.min() >= 0
    assert np.all(depth[..., :4].sum(-1) == 1)
    assert np.all(gates[..., -1] == 1)
    save("selection", selections)
    return x, depth, gates, prev


def report(seeds=SEEDS):
    x, depth, gates, prev = collect(seeds)
    rows = []
    decisions = []
    contrasts = []
    draws = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000) / 64
    for group, span in GROUPS:
        graph = {}
        for a, arm in enumerate(ARMS):
            for h, kind in enumerate(KINDS):
                z = gates[a, h, :, :, span]
                for j, s in enumerate([*seeds, "all"]):
                    n, hits, fp, tp, perfect, trials = (
                        (z if s == "all" else z[j : j + 1]).reshape(-1, 6).sum(0)
                    )
                    decisions.append(
                        dict(
                            group=group,
                            arm=arm,
                            kind=kind,
                            seed=s,
                            n=n,
                            accuracy=hits / n,
                            false_stop=fp / (n - trials),
                            terminal_recall=tp / trials,
                            complete=perfect / trials,
                        )
                    )
            for m, mode in enumerate(MODES):
                d = depth[a, m, :, :, span].mean((2, 3, 4))
                for mi, mask in enumerate(MASKS):
                    v = bygraph(x[a, m, mi, :, :, span])
                    u = np.concatenate([v, d], 2)
                    graph[arm, mode, mask] = v
                    for j, s in enumerate([*seeds, "all"]):
                        rates = u.mean((0, 1)) if s == "all" else u[j].mean(0)
                        rows.append(
                            dict(
                                group=group,
                                arm=arm,
                                mode=mode,
                                mask=mask,
                                seed=s,
                                **dict(zip([*METRICS, *EXTRA], rates)),
                            )
                        )
        if group != "held":
            continue
        graph["previous", "free", "period_end"] = bygraph(prev[:, :, span])

        def compare(a, b):
            d = (graph[a] - graph[b]).mean(0)
            lo, hi = np.quantile(draws @ d, [0.025, 0.975], axis=0)
            for i, k in enumerate(METRICS):
                contrasts.append(
                    dict(
                        condition="/".join(a),
                        base="/".join(b),
                        metric=k,
                        delta=d[:, i].mean(),
                        low=lo[i],
                        high=hi[i],
                    )
                )

        for mode in MODES:
            compare(("isolated", mode, "both"), ("shared", mode, "none"))
            for arm in ARMS:
                chosen = "both" if arm == "isolated" else "none"
                for mask in MASKS[1:]:
                    compare((arm, mode, mask), (arm, mode, "none"))
                if mode in KINDS:
                    compare((arm, mode, chosen), (arm, "matched", chosen))
                if mode != "given":
                    compare((arm, mode, chosen), ("previous", "free", "period_end"))
                if mode == "preview":
                    compare((arm, mode, chosen), (arm, "direct", chosen))
    save("summary", rows)
    save("gates", decisions)
    save("contrasts", contrasts)


if __name__ == "__main__":
    report()
