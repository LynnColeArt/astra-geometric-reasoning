"""Classify the first divergence on each trajectory and verify prefix causality."""

import json
from collections import Counter, defaultdict
from dual_score import ROOT, read, SEEDS, GRAMMARS, key, KINDS, save


def diagnose(seeds=SEEDS):
    counts = defaultdict(Counter)
    checks = []
    for seed in seeds:
        data = list(read(ROOT / f"BTR-{seed}-dual.csv"))
        verified = {(key(r), r["arm"]): r for r in data if r["mode"] == "given"}
        diff = []
        for r in data:
            if r["mode"] not in KINDS:
                continue
            ref = verified[key(r), r["arm"]]
            target = json.loads(ref["ids"])
            path = json.loads(r["ids"])
            expected = json.loads(ref[r["mode"]])
            gate = json.loads(r[r["mode"]])
            d = target.count(13)
            j = 0
            first = "traversal"
            for a, b in zip(path, target):
                if a != b:
                    break
                if a == 13:
                    diff.append(abs(gate[j] - expected[j]))
                    if gate[j] > 0:
                        first = "exact" if j == d - 1 else "premature_stop"
                        break
                    if j == d - 1:
                        first = "missed_stop"
                        break
                    j += 1
            assert (first == "exact") == bool(int(r["exact"]))
            group = "held" if r["grammar"] in GRAMMARS[:4] else "familiar"
            for s in (seed, "all"):
                for depth in (d, "all"):
                    counts[group, s, r["arm"], r["mode"], depth][first] += 1
        assert max(diff) < 0.005
        checks.append(dict(seed=seed, matched_decisions=len(diff), max_logit_difference=max(diff)))
    result = []
    for (group, s, a, m, d), c in counts.items():
        result.append(
            dict(
                group=group,
                seed=s,
                arm=a,
                mode=m,
                depth=d,
                n=sum(c.values()),
                **{k: c[k] for k in ["exact", "traversal", "premature_stop", "missed_stop"]},
            )
        )
    save("first_error", result)
    save("prefix_checks", checks)


if __name__ == "__main__":
    diagnose()
