"""Audit common trajectories, reproduce previous decisions, and bootstrap by graph."""

import csv
import json
from pathlib import Path
import numpy as np
from token_score import read, GROUPS, GRAMMARS, key, SEEDS, audit, frozen, bygraph, METRICS

ROOT = Path("stop")
ARMS = ("learned", "oracle", "trajectory", "hybrid")


def save(name, data):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def collect(seeds, trim=""):
    ref = audit()
    x = np.full((4, len(seeds), 64, 6, 2, 2, 4), -1, dtype=np.int8)
    checks = []
    examples = []
    for j, seed in enumerate(seeds):
        name = "BTR-" + seed
        h = frozen(Path("dual/eval.log"))[name]
        assert all(frozen(ROOT / (s + ".log"))[name] == h for s in ["roll", "policy"])
        if trim:
            assert frozen(ROOT / (trim + ".log"))[name] == h
            main = {key(r): r for r in read(ROOT / (name + "-stop.csv"))}
        old = {
            key(r): r
            for r in read(Path("dual") / (name + "-dual.csv"))
            if r["arm"] == "isolated" and r["mode"] == "direct"
        }
        paths = {
            key(r): json.loads(r["ids"])
            for r in read(Path("isolation") / (name + "-isolate.csv"))
            if r["mode"] == "given"
        }
        diff = []
        changed = 0
        output = name + "-" + trim if trim else name
        for r in read(ROOT / (output + "-stop.csv")):
            if trim:
                orig = main[key(r)]
                assert all(
                    orig[s] == r[s] for s in ["ids", "old", "states", "learned_stop", "oracle_stop"]
                )
            k = key(r)
            g, t, b, c = k
            gold = ref[k]["gold"]
            assert gold == int(r["gold"])
            goal = paths[k]
            ids = json.loads(r["ids"])
            assert len(ids) == 32 and 23998 not in ids
            pos = [i + 1 for i, v in enumerate(ids) if v == 13]
            states = json.loads(r["states"])
            z = json.loads(r["old"])
            u = json.loads(r["new"])
            assert len(pos) == len(z) == len(u) == len(states)
            assert np.isfinite(z + u).all()
            assert states.count("end") <= 1
            for cut, state in zip(pos, states):
                assert (state == "end") == (ids[:cut] == goal)
                assert (state == "continue") == (cut < len(goal) and ids[:cut] == goal[:cut])
            eligible = ids[: len(goal)] == goal
            cuts = [[p for p, v in zip(pos, logits) if v > 0] for logits in (z, u)]
            expected = [
                next(iter(cuts[0]), 0),
                len(goal) if eligible else 0,
                next(iter(cuts[1]), 0),
                next(
                    (p for p, s, v in zip(pos, states, u) if s == "end" or (s == "dead" and v > 0)),
                    0,
                ),
            ]
            prev = old.pop(k)
            assert ids[: expected[0] or 32] == json.loads(prev["ids"])
            assert bool(expected[0]) == bool(int(prev["valid"]))
            row = dict(
                seed=seed,
                graph=g,
                grammar=t,
                flip=b,
                subject=c,
                depth=len(ref[k]["proof"]),
                reachable=int(eligible),
            )
            seen = {}
            for a, arm in enumerate(ARMS):
                cut = int(r[arm + "_stop"] or 0)
                assert cut == expected[a]
                valid = cut > 0
                exact = valid and ids[:cut] == goal
                if arm in ("oracle", "hybrid"):
                    assert exact == eligible
                val = r[arm + "_gap"]
                assert bool(val) == valid
                if valid:
                    assert np.isfinite(float(val))
                    assert val == seen.setdefault(cut, val)
                    if arm == "learned":
                        diff.append(abs(float(val) - float(prev["both"])))
                        changed += int((float(val) > 0) != (float(prev["both"]) > 0))
                hit = valid and (float(val) > 0) == bool(gold)
                idx = a, j, g, GRAMMARS.index(t), b, c
                assert x[idx][0] == -1
                x[idx] = hit, exact, hit and exact, valid
                row[arm] = (
                    "exact"
                    if exact
                    else "early"
                    if valid and cut < len(goal) and ids[:cut] == goal[:cut]
                    else "missed"
                    if eligible
                    else "off_path"
                )
                row[arm + "_hit"] = int(hit)
            examples.append(row)
        assert not old
        checks.append(dict(seed=seed, n=len(diff), changed=changed, max_error=max(diff)))
    prefix = trim + "-" if trim else ""
    save(prefix + "checks", checks)
    save(prefix + "outcomes", examples)
    assert x.min() >= 0 and not any(r["changed"] for r in checks)
    return x


def report(seeds=SEEDS, trim=""):
    prefix = trim + "-" if trim else ""
    x = collect(seeds, trim)
    estimates = []
    comparisons = []
    transitions = []
    counts = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000) / 64
    for group, span in GROUPS:
        graphs = {}
        for a, arm in enumerate(ARMS):
            z = bygraph(x[a, :, :, span])
            graphs[arm] = z.mean(0)
            for j, seed in enumerate([*seeds, "all"]):
                rates = graphs[arm].mean(0) if seed == "all" else z[j].mean(0)
                estimates.append(
                    dict(
                        group=group,
                        arm=arm,
                        seed=seed,
                        **dict(zip(METRICS, rates)),
                        conditional_answer=rates[0] / rates[3] if rates[3] else "",
                    )
                )
        if group != "held":
            continue
        for i, a in enumerate(ARMS):
            for j, b in enumerate(ARMS[:i]):
                d = graphs[a] - graphs[b]
                lo, hi = np.quantile(counts @ d, [0.025, 0.975], axis=0)
                for m, metric in enumerate(METRICS):
                    comparisons.append(
                        dict(
                            arm=a,
                            base=b,
                            metric=metric,
                            delta=d[:, m].mean(),
                            low=lo[m],
                            high=hi[m],
                        )
                    )
                    if m < 4:
                        v = x[i, :, :, :4, ..., m] - x[j, :, :, :4, ..., m]
                        transitions.append(
                            dict(
                                arm=a,
                                base=b,
                                metric=metric,
                                fixed=(v > 0).sum(),
                                broke=(v < 0).sum(),
                            )
                        )
    save(prefix + "summary", estimates)
    save(prefix + "contrasts", comparisons)
    save(prefix + "changes", transitions)


if __name__ == "__main__":
    report()
    report(trim="trim")
    report(trim="prefix")
