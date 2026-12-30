"""Verify prompt-only composition against saved predictions on a mixed grammar sample."""

import csv
from common import rows
from split_infer import infer
from four_score import key

if __name__ == "__main__":
    data = list(rows("adapt-test.jsonl"))[::65]
    with open("BTR-1701-split.csv") as f:
        ref = {(r["arm"], key(r)): r for r in csv.DictReader(f) if r["mode"] == "free"}
    for arm in ["combined", "handoff"]:
        predictions = infer(1701, arm, [r["prompt"] for r in data])
        for r, pred in zip(data, predictions, strict=True):
            target = ref[arm, key(r)]
            assert pred["proof"] == target["text"]
            assert pred["verdict"] == (None if target["gap"] == "" else float(target["gap"]) > 0)
        print(arm, len(data), "proofs and verdicts verified")
