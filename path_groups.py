"""Compare grouped paths, controlled mediators and the original node screen."""

from path_score import load, pool, write, SEEDS, paths, score
import numpy as np
from score import interval


def groups(d):
    for key, x in d.items():
        if not key.endswith("_plus"):
            continue
        minus = d[key[:-4] + "minus"]
        diff = x - minus
        yield dict(
            condition=key[:-5],
            n=len(x),
            mean=diff.mean(),
            median=np.median(diff),
            positive=int((diff > 0).sum()),
            forward=int(((x > 0) & (minus < 0)).sum()),
            reverse=int(((x < 0) & (minus > 0)).sum()),
        )


def controls(d):
    y = d["gold"]
    early = d["early"] * y > 0
    correct = d["native"] * y > 0
    for node in (
        "A8.3",
        "A8.7",
        "A8.M",
        "A10.4",
        "A11.M",
        "ablate4",
        "ablate3_direct",
        "ablate3_noMLP",
        "ablate3_noAttn",
    ):
        right = d[node] * y > 0
        for target in (-1, 1):
            eligible = early & (y == target)
            good = correct & eligible
            bad = ~correct & eligible
            yield dict(
                node=node,
                sign=target,
                lost=int(bad.sum()),
                repaired=int((bad & right).sum()),
                intact=int(good.sum()),
                broken=int((good & ~right).sum()),
            )


def results(splits):
    summary, signs, early, details, intervals = [], [], [], [], []
    transfers = []
    for split in splits:
        sets = []
        for suffix in ("paths", "edges", "follow"):
            runs = [load(split, s, suffix) for s in SEEDS]
            sets.append([*runs, pool(runs)])
        for seed, first, second, last in zip([*SEEDS, "all"], *sets):
            for a, b in [
                (first["A8.3"], last["ablate3"]),
                (second["plus"], last["free_plus"]),
                (second["minus"], last["free_minus"]),
            ]:
                np.testing.assert_allclose(a, b, atol=0.001)
            meta = dict(split=split, seed=seed)
            summary.extend(dict(**meta, **r) for r in groups(last))
            early.extend(dict(**meta, **r) for r in paths(second))
            d = {**first, **last}
            signs.extend(dict(**meta, **r) for r in controls(d))
            details.extend(dict(**meta, **r) for r in score(last) if r["node"].startswith("ablate"))
            # Select a cached donor by the trial's own sign. Block 8 requires a second pass.
            if seed == "all":
                source = np.concatenate(
                    [np.load(f"signed/BTR-{s}-{split}-signed.npz")["direction"] for s in SEEDS]
                )
            else:
                source = np.load(f"signed/BTR-{seed}-{split}-signed.npz")["direction"]
            chosen = {k: last[k] for k in ("identity", "gold", "native", "early")}
            for panel in ("free", "four", "other"):
                for slot in (7, 8):
                    chosen[f"{panel}_{slot}"] = np.where(
                        source[:, slot] > 0, last[panel + "_plus"], last[panel + "_minus"]
                    )
            transfers.extend(dict(**meta, **r) for r in score(chosen))
            if seed == "all":
                for name in ("free", "four", "other", "four_noMLP", "four_noAttn", "four_direct"):
                    delta = last[name + "_plus"] - last[name + "_minus"]
                    low, high = interval(delta, last["group"])
                    intervals.append(
                        dict(split=split, condition=name, mean=delta.mean(), low=low, high=high)
                    )
    for name, records in [
        ("combined", summary),
        ("polarity", signs),
        ("early", early),
        ("downstream", details),
        ("intervals", intervals),
        ("transfers", transfers),
    ]:
        write(name, records)


if __name__ == "__main__":
    results(("language", "primary", "depth"))
