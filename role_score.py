"""Replay and score fixed-trace role interventions using graph-paired contrasts."""

import csv
import json
from pathlib import Path
import numpy as np
from four_score import audit, key, SEEDS, GRAMMARS
from full_check import frozen

ROOT = Path("roles")


def save(name, rows):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect():
    ref = audit()
    shape = (3, 2, 64, 6, 2, 2)
    exact = np.full(shape, -1, dtype=np.int8)
    checks = []
    for j, seed in enumerate(SEEDS):
        name = "BTR-" + seed
        assert frozen(ROOT / "roles.log")[name] == frozen(Path("isolation/isolate.log"))[name]
        with open("isolation/" + name + "-isolate.csv") as f:
            old = {(key(r), r["mode"]): r for r in csv.DictReader(f)}
        assert frozen(ROOT / "detail.log")[name] == frozen(ROOT / "roles.log")[name]
        with (ROOT / (name + "-detail.csv")).open() as f:
            dreader = csv.DictReader(f)
            extra = dreader.fieldnames[10:]
            detail = {(key(r), r["mode"]): r for r in dreader}
        with (ROOT / (name + "-roles.csv")).open() as f:
            reader = csv.DictReader(f)
            if j == 0:
                names = reader.fieldnames[8:] + extra
                assert len(names) == 49
                y = np.empty((*shape, len(names)), dtype=np.int8)
            diff = []
            for r in reader:
                k = key(r)
                sub = detail.pop((k, r["mode"]))
                assert all(sub[n] == r[n] for n in ["tags", "none", "proof", "gold", "trace"])
                r.update(sub)
                a = old.pop((k, r["mode"]))
                assert a["trace"] == r["trace"] and int(r["gold"]) == ref[k]["gold"]
                tag = r["tags"]
                assert set(tag) == set("01234567") and tag.endswith(
                    "5" + "6" * len(json.loads(a["ids"])) + "7"
                )
                g, t, b, c = k
                idx = (j, ["given", "free"].index(r["mode"]), g, GRAMMARS.index(t), b, c)
                assert exact[idx] == -1
                exact[idx] = int(r["trace"])
                z = np.array([float(r[n]) for n in names])
                assert np.isfinite(z).all()
                y[idx] = (z > 0) == bool(int(r["gold"]))
                prior = np.array([float(a["retain_-"]), float(a["retain_K"])])
                diff.append([*abs(z[:2] - prior), *((z[:2] > 0) != (prior > 0))])
                assert z[names.index("context")] == z[names.index("except_suffix")]
                assert z[names.index("suffix")] == z[names.index("except_context")]
            assert not old and not detail
            d = np.array(diff)
            checks.append(
                dict(
                    seed=seed,
                    n=len(d),
                    max_none=d[:, 0].max(),
                    max_all=d[:, 1].max(),
                    changed_none=int(d[:, 2].sum()),
                    changed_all=int(d[:, 3].sum()),
                )
            )
    save("checks", checks)
    assert exact.min() >= 0
    assert all(r["changed_none"] == r["changed_all"] == 0 for r in checks)
    return names, y, exact


def report():
    names, y, e = collect()
    changes = []
    for j, seed in enumerate(SEEDS):
        x = y[j, 1, :, :4]
        for i, n in enumerate(names):
            delta = x[..., i] - x[..., 0]
            changes.append(
                dict(
                    seed=seed,
                    role=n,
                    fixed=int((delta > 0).sum()),
                    broke=int((delta < 0).sum()),
                    different_from_proof=int((x[..., i] != x[..., names.index("proof")]).sum()),
                )
            )
    save("changes", changes)
    rows = []
    diffs = []
    rng = np.random.default_rng(1701)
    counts = rng.multinomial(64, np.full(64, 1 / 64), size=10000) / 64
    for m, mode in enumerate(["given", "free"]):
        for group, s in [("held", slice(4)), ("familiar", slice(4, 6))] + [
            (t, slice(i, i + 1)) for i, t in enumerate(GRAMMARS)
        ]:
            x = y[:, m, :, s]
            joint = x * e[:, m, :, s, ..., None]
            metrics = np.stack(
                [
                    x.mean((2, 3, 4)),
                    joint.mean((2, 3, 4)),
                    x.min(3).mean((2, 3)),
                    x.min((3, 4)).mean(2),
                ],
                -1,
            )
            for j, seed in enumerate([*SEEDS, "all"]):
                v = metrics.mean(0) if seed == "all" else metrics[j]
                for i, n in enumerate(names):
                    rows.append(
                        dict(
                            group=group,
                            mode=mode,
                            seed=seed,
                            role=n,
                            **dict(zip(["answer", "joint", "pair", "quartet"], v[:, i].mean(0))),
                        )
                    )
                if group != "held":
                    continue
                for n in names[1:14] + names[38:]:
                    pairs = [("vs_none", n, "none"), ("vs_all", n, "all")]
                    if n in names[38:]:
                        pairs.append(("vs_proof", n, "proof"))
                    elif n != "all":
                        pairs.extend(
                            [("vs_random", n, "random_" + n), ("last_added", "all", "except_" + n)]
                        )
                    for contrast, a, b in pairs:
                        d = v[:, names.index(a), 0] - v[:, names.index(b), 0]
                        low, high = np.quantile(counts @ d, [0.025, 0.975])
                        diffs.append(
                            dict(
                                mode=mode,
                                seed=seed,
                                role=n,
                                contrast=contrast,
                                delta=d.mean(),
                                low=low,
                                high=high,
                            )
                        )
    save("summary", rows)
    save("contrasts", diffs)


if __name__ == "__main__":
    report()
