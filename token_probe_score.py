"""Score per-interface probes of the representation immediately before Answer."""

import json
import numpy as np
from token_score import ROOT, read, save, key, audit, SEEDS, GROUPS, GRAMMARS, ARMS, frozen
from pathlib import Path


def report(seeds=SEEDS):
    ref = audit()
    train = [json.loads(line) for line in open("adapter/adapt-train.jsonl")]
    vocab = {v: i for i, v in enumerate(sorted({r["proof"][-1] for r in train}))}
    arms = [a for a in ARMS[:5] if a != "answer"]
    y = np.full((len(seeds), 4, 12, 64, 6, 2, 2, 4), -1, dtype=np.int8)
    for j, seed in enumerate(seeds):
        name = "BTR-" + seed
        assert frozen(ROOT / "trace.log")[name] == frozen(Path("split/eval.log"))[name]
        for r in read(ROOT / (name + "-token-probes.csv")):
            a = ref[key(r)]
            assert int(r["true_cat"]) == vocab.get(a["proof"][-1], -1)
            assert int(r["gold"]) == a["gold"]
            g, t, b, c = key(r)
            idx = (j, arms.index(r["arm"]), int(r["block"]), g, GRAMMARS.index(t), b, c)
            assert y[idx][0] == -1
            y[idx] = [
                r["true_cat"] == r["pred_cat"],
                (float(r["sign_score"]) > 0) == bool(a["gold"]),
                r["true_cat"] == r["shuffled_cat"],
                (float(r["shuffled_sign"]) > 0) == bool(a["gold"]),
            ]
    assert y.min() >= 0
    results = []
    for group, span in GROUPS:
        scores = y[:, :, :, :, span].mean((3, 4, 5, 6))
        for j, seed in enumerate([*seeds, "all"]):
            s = scores.mean(0) if seed == "all" else scores[j]
            for i, arm in enumerate(arms):
                for layer, val in enumerate(s[i]):
                    results.append(
                        dict(
                            group=group,
                            seed=seed,
                            arm=arm,
                            block=layer,
                            **dict(
                                zip(["category", "sign", "shuffled_category", "shuffled_sign"], val)
                            ),
                        )
                    )
    save("probes", results)


if __name__ == "__main__":
    report()
