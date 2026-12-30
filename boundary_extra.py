"""Independent checks of emitted tokens and partial substitutions."""

import numpy as np
import json
from pathlib import Path
from boundary_effects import ROOT, SEEDS, HELD, frozen, key, read, save


def generated():
    results = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "generated.log")[name] == frozen(ROOT / "trace.log")[name]
        a = np.load(ROOT / (name + "-generated.npz"))
        old = np.load(ROOT / (name + "-boundary.npz"))
        assert np.array_equal(a["vocab"], old["vocab"])
        new_dot, old_dot = a["dot"], old["dot"]
        raw = [r for r in read(Path("isolation") / (name + "-isolate.csv")) if r["mode"] == "free"]
        test = [json.loads(line) for line in open("adapter/adapt-test.jsonl")]
        meta = []
        seen = 0
        for r, t in zip(raw, test, strict=True):
            assert key(r) == key(t)
            count = json.loads(r["ids"]).count(13)
            if int(r["trace"]):
                assert count == len(t["proof"])
                assert np.allclose(
                    new_dot[len(meta) : len(meta) + count, :, 1],
                    old_dot[seen : seen + count, :, 1],
                    atol=0.002,
                )
            seen += len(t["proof"])
            meta.extend(
                [(r["grammar"] in HELD, j == count - 1, int(r["trace"])) for j in range(count)]
            )
        held, final, exact = np.array(meta, dtype=bool).T
        z = a["dot"]
        assert len(z) == len(meta) and np.isfinite(z).all()
        for group, subset in [("held", held), ("familiar", ~held)]:
            for phase, m in [("final", final), ("earlier", ~final)]:
                for quality, q in [("all", True), ("exact", exact), ("wrong", ~exact)]:
                    select = subset & m & q
                    if not select.any():
                        continue
                    for i in range(12):
                        c = (z[select, i, 0] == a["category"][select]).sum()
                        y = ((z[select, i, 1] > 0) == a["sign"][select]).sum()
                        results.append(
                            dict(
                                seed=seed,
                                group=group,
                                phase=phase,
                                quality=quality,
                                block=i,
                                n=select.sum(),
                                category_hits=c,
                                sign_hits=y,
                            )
                        )
    save("generated", results)


def separate():
    results = []
    for seed in SEEDS:
        name = "BTR-" + seed
        assert frozen(ROOT / "separate.log")[name] == frozen(ROOT / "patch.log")[name]
        raw = read(ROOT / (name + "-separate.csv"))
        ref = read(ROOT / (name + "-patch.csv"))
        data = {(key(r), r["sep"], r["scope"]): float(r["gap"]) for r in raw}
        assert len(data) == len(raw) == 1536 * 7
        base = {key(r): int(r["gold"]) for r in ref if r["sep"] == "dot"}
        for r in ref:
            if r["sep"] == "dot":
                assert abs(data[key(r), "dot", "none"] - float(r["shared"])) < 0.001
            else:
                data[key(r), r["sep"], "both"] = float(r["shared"])
        for group in ["held", "familiar"]:
            sel = [k for k in base if (k[1] in HELD) == (group == "held")]
            for sep, scope in sorted({(s, t) for k, s, t in data}):
                hits = sum((data[k, sep, scope] > 0) == base[k] for k in sel)
                results.append(
                    dict(
                        seed=seed,
                        group=group,
                        sep=sep,
                        scope=scope,
                        n=len(sel),
                        hits=hits,
                        accuracy=hits / len(sel),
                    )
                )
    save("separators", results)


if __name__ == "__main__":
    generated()
    separate()
