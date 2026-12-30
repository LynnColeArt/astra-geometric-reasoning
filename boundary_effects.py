"""Paired effects of residual swaps and separator substitutions on True minus False."""

from four_score import key
import csv
import numpy as np
from pathlib import Path
from boundary_score import SEPS, SEEDS, ROOT, save, frozen, HELD


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(seeds=SEEDS):
    tests = []
    checks = []
    for seed in seeds:
        name = "BTR-" + seed
        assert frozen(ROOT / "patch.log")[name] == frozen(Path("isolation/isolate.log"))[name]
        ref = {
            key(r): r for r in read(Path("roles") / (name + "-roles.csv")) if r["mode"] == "given"
        }
        for r in read(Path("roles") / (name + "-detail.csv")):
            if r["mode"] == "given":
                ref[key(r)]["periods"] = r["periods"]
        data = read(ROOT / (name + "-patch.csv"))
        test = {(key(r), r["sep"]): r for r in data}
        assert len(data) == len(test) == len(ref) * 4 == 6144
        d = []
        for k, r in ref.items():
            z = test[k, "dot"]
            assert z["gold"] == r["gold"]
            delta = []
            for a, b in [("shared", "none"), ("restore", "periods"), ("all_keys", "all")]:
                u = float(z[a])
                v = float(r[b])
                delta.append([abs(u - v), int((u > 0) != (v > 0))])
            d.append(delta)
            g, t, b, c = k
            flip = test[(g, t, 1 - b, c), "dot"]
            assert (float(z["full"]) > 0) == (float(flip["shared"]) > 0)
            assert abs(float(z["step" + z["depth"]]) - float(z["final"])) < 0.001
        e = np.array(d)
        checks.append(
            dict(seed=seed, n=len(d), max_error=e[:, :, 0].max(), changed=int(e[:, :, 1].sum()))
        )
        tests.append(test)
    save("patch-checks", checks)
    assert not any(r["changed"] for r in checks)
    keys = sorted(ref)
    gold = np.array([int(ref[k]["gold"]) for k in keys])
    graph = np.array([k[0] for k in keys])
    lookup = {k: i for i, k in enumerate(keys)}
    flip = np.array([lookup[g, t, 1 - b, c] for g, t, b, c in keys])
    subject = np.array([lookup[g, t, b, 1 - c] for g, t, b, c in keys])
    groups = {
        "held": np.array([k[1] in HELD for k in keys]),
        "familiar": np.array([k[1] not in HELD for k in keys]),
    }
    groups.update({t: np.array([k[1] == t for k in keys]) for t in HELD})
    draws = np.random.default_rng(1701).multinomial(64, [1 / 64] * 64, size=10000)
    result = []

    def arr(tag, field):
        return np.array([[float(test[k, tag][field] or "nan") for k in keys] for test in tests])

    dot = arr("dot", "shared")
    for sep in SEPS:
        base = arr(sep, "shared")
        fields = ["shared", "restore", "all_keys", "sign"]
        if sep == "dot":
            fields += [
                "step1",
                "step2",
                "step3",
                "step4",
                "nonfinal1",
                "nonfinal2",
                "nonfinal3",
                "final",
                "preceding",
                "answer",
                "subject_swap",
                "same_sign",
                "full",
            ]
        for field in fields:
            if field.startswith("nonfinal"):
                z = arr(sep, "step" + field[-1])
                z[arr(sep, "depth") <= int(field[-1])] = np.nan
            else:
                z = arr(sep, field)
            old = dot if field == "shared" else base
            ok = (old > 0) == gold
            post = (z > 0) == gold
            delta = post.astype(float) - ok
            margin = (z - old) * (2 * gold - 1)
            valid = np.isfinite(z)
            for group, g in groups.items():
                for j, seed in enumerate([*seeds, "all"]):
                    mask = valid & g
                    if seed != "all":
                        mask = mask & (np.arange(len(seeds))[:, None] == j)
                    if not mask.any():
                        continue
                    lower = upper = ""
                    if seed == "all" and group == "held":
                        total = np.bincount(graph, weights=mask.sum(0))
                        diff = np.bincount(graph, weights=(delta * mask).sum(0))
                        lower, upper = np.quantile((draws @ diff) / (draws @ total), [0.025, 0.975])
                    paired = (
                        mask
                        & ok
                        & ok[
                            :,
                            subject
                            if field == "subject_swap"
                            else (flip[subject] if field == "same_sign" else flip),
                        ]
                    )
                    result.append(
                        dict(
                            group=group,
                            seed=seed,
                            sep=sep,
                            patch=field,
                            n=mask.sum(),
                            base=ok[mask].mean(),
                            answer=post[mask].mean(),
                            delta=delta[mask].mean(),
                            low=lower,
                            high=upper,
                            changed=(ok != post)[mask].mean(),
                            signed_shift=margin[mask].mean(),
                            pairs_n=paired.sum(),
                            pair_reversal=(~post[paired]).mean() if paired.any() else "",
                        )
                    )
    save("effects", result)


if __name__ == "__main__":
    summarize()
