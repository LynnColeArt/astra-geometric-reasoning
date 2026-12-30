"""Re-fit the answer-only rank-one adapter independently of all proof adapters."""

from pathlib import Path
import four_train
from lg_adapter import SEEDS


if __name__ == "__main__":
    four_train.ARMS = ("both",)
    for seed in SEEDS:
        four_train.train(seed)
        tag = f"BTR-{seed}"
        Path(tag + "-both.safetensors").rename(tag + "-polarity.safetensors")
        Path(tag + "-curve.csv").rename(tag + "-polarity-curve.csv")
