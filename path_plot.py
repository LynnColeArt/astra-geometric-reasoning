"""Final-period to answer sensitivity measured by signed logit changes."""

import matplotlib.pyplot as plt
import numpy as np
from terminal_score import read
from path_score import ROOT


def plot():
    def extract(file, key):
        return {
            r[key]: float(r["mean"])
            for r in read(ROOT / file)
            if r["seed"] == "all" and r["split"] == "language"
        }

    early = extract("early.csv", "receiver")
    pooled = extract("combined.csv", "condition")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.02]}
    )
    fig.subplots_adjust(left=0.065, right=0.96, bottom=0.16, top=0.71, wspace=0.58)
    fig.text(
        0.055, 0.91, "How the final category influences the verdict", fontsize=16, weight="bold"
    )
    fig.text(
        0.055,
        0.835,
        "Change in True minus False logits between opposite sign edits after block 7   •   588 exact proofs",
        fontsize=10,
    )
    heads = range(12)
    effects = [early["A8." + str(i)] for i in heads]
    left.bar(heads, effects, color=["#006b71" if i in (5, 7, 9, 10) else "#a1aeba" for i in heads])
    left.set(xticks=list(heads), xlabel="Head in block 8", ylim=(-0.2, 3.6), yticks=[0, 1, 2, 3])
    left.set_title("One answer head at a time", loc="left", weight="bold", fontsize=11)
    for i, v in enumerate(effects):
        if v > 0.5:
            left.text(i, v + 0.07, f"{v:.2f}", ha="center", fontsize=9)
    labels = [
        "All paths",
        "Four heads",
        "Other paths",
        "Four, MLPs fixed",
        "Four, later heads fixed",
        "Four, direct only",
    ]
    vals = [
        pooled[k] for k in ("free", "four", "other", "four_noMLP", "four_noAttn", "four_direct")
    ]
    right.barh(
        np.arange(6), vals, color=["#435270", "#006b71", "#a1aeba"] + ["#ad551d"] * 3, height=0.65
    )
    right.set(yticks=np.arange(6), yticklabels=labels, xlim=(0, 6.35), xlabel="Mean logit change")
    right.invert_yaxis()
    for i, v in enumerate(vals):
        right.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=10)
    right.set_title("Combined paths and downstream effects", loc="left", weight="bold", fontsize=11)
    for ax, axis in [(left, "y"), (right, "x")]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e3e7eb")
    fig.savefig(ROOT / "paths.png", dpi=135)


if __name__ == "__main__":
    plot()
