"""Separate formatting, answer readout and exact path errors in the BTR runs."""

import csv
import gzip
import json
from collections import Counter
from sub_report import OUT, SEEDS, save


def diagnose():
    with gzip.open(OUT / "reference.json.gz") as f:
        ref = {(q["group"], str(q["variant"])): q for q in json.load(f)}
    details = []
    for split in ("primary", "depth", "language"):
        for task, mode in [("B", "native"), ("B", "first"), ("T", "first")]:
            counts = Counter()
            for seed in SEEDS:
                with (OUT / f"BTR-{seed}-{split}.csv").open() as f:
                    for r in csv.DictReader(f):
                        if (r["task"], r["mode"]) != (task, mode):
                            continue
                        q = ref[r["group"], r["variant"]]
                        text = r["generated"]
                        expected = " " + ". ".join(q["proof"][:-1]) + ". Answer"
                        counts["trials"] += 1
                        counts["exact"] += int(r["trace"])
                        counts["text_exact"] += text == expected
                        counts["strip_articles"] += text.replace(" a ", " ") == expected
                        counts["answer_only"] += int(r["answer"]) and not int(r["trace"])
                        counts["proof_only"] += int(r["trace"]) and not int(r["answer"])
                        counts["all_hops_called"] += (
                            int(r["calls"]) == q["depth"] - 1 if task == "T" else 0
                        )
            details.append(dict(split=split, task=task, mode=mode, **counts))
    save("diagnostics", details)


if __name__ == "__main__":
    diagnose()
