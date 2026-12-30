"""Check frozen parameter fingerprints, ranks and replication of polarity weights."""

import json
import struct
from pathlib import Path
import numpy as np
from full_check import frozen
from split_score import ROOT, SEEDS, records


def tensors(path, rank):
    with path.open("rb") as f:
        fields = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        raw = f.read()
    assert len(raw) == rank * 4096 * 4 and len(fields) == 8
    weights = {}
    for op in "QKVO":
        for factor in "ab":
            key = f"ops.{op}.{factor}.weight"
            field = fields[key]
            assert field["dtype"] == "F32"
            start, end = field["data_offsets"]
            w = np.frombuffer(raw[start:end], dtype="<f4").reshape(field["shape"])
            assert np.isfinite(w).all() and np.linalg.norm(w) > 0 and min(w.shape) == rank
            weights[key] = w
    return weights


def check():
    old = frozen(Path("adapter/train.log"))
    verdict = frozen(ROOT / "polarity.log")
    evaluation = frozen(ROOT / "eval.log")
    train = {
        tuple(t[:2]): t[3]
        for line in (ROOT / "train.log").read_text().splitlines()
        if " frozen " in line
        for t in [line.split()]
    }
    for seed in SEEDS:
        name = "BTR-" + seed
        assert old[name] == verdict[name] == evaluation[name]
        for label in ("traversal", "joint", "polarity"):
            prefix = name + "-" + label
            best = min(records(prefix + "-curve.csv"), key=lambda r: float(r["dev_loss"]))
            assert int(best["epoch"]) > 0 and best["best"] == "1"
            w = tensors(ROOT / (prefix + ".safetensors"), 2 if label == "joint" else 1)
            if label == "polarity":
                previous = tensors(Path("adapter") / (name + "-both.safetensors"), 1)
                print(
                    name,
                    "max polarity weight difference",
                    max(abs(w[k] - previous[k]).max() for k in w),
                )
            else:
                assert train[name, label] == old[name]
            print(prefix, "epoch", best["epoch"], "verified")


if __name__ == "__main__":
    check()
