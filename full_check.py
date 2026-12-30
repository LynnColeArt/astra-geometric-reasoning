"""Confirm training scope, selected adapter sizes, base identities and per-epoch selection."""

import json
import struct
from pathlib import Path
import numpy as np
from full_score import ROOT, SEEDS, records


def frozen(path):
    return {
        line.split()[0]: line.split()[2]
        for line in path.read_text().splitlines()
        if " frozen " in line
    }


def audit_models():
    old = frozen(Path("adapter/train.log"))
    train = frozen(ROOT / "train.log")
    evaluation = frozen(ROOT / "eval.log")
    for seed in SEEDS:
        name = "BTR-" + seed
        for label in ["full", "proof"]:
            prefix = name + "-" + label
            assert old[name] == train[prefix] == evaluation[name]
            curve = records(prefix + "-curve.csv")
            best = min(curve, key=lambda r: float(r["dev_loss"]))
            assert int(best["epoch"]) > 0 and best["best"] == "1"
            assert all((float(r["proof_loss"]) > 0) == (label == "proof") for r in curve[1:])
            with (ROOT / (prefix + ".safetensors")).open("rb") as f:
                spec = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                raw = f.read()
            assert len(raw) == 4096 * 4 and len(spec) == 8
            for op in "QKVO":
                for factor in "ab":
                    field = spec[f"ops.{op}.{factor}.weight"]
                    assert field["dtype"] == "F32"
                    start, end = field["data_offsets"]
                    w = np.frombuffer(raw[start:end], dtype="<f4").reshape(field["shape"])
                    assert np.isfinite(w).all() and np.linalg.norm(w) > 0 and min(w.shape) == 1
            print(prefix, "epoch", best["epoch"], "verified")


if __name__ == "__main__":
    audit_models()
