"""Render the unfamiliar-grammar layer sweep from the scored records."""

import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot():
    with open("signed/layers.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "language" and r["seed"] == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.75), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.71, bottom=0.20, wspace=0.11)
    fig.text(
        0.07,
        0.917,
        "Where can a linear readout recover the correct verdict?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.07,
        0.852,
        "588 exact proofs in unfamiliar wording   •   Three frozen GPT-2 checkpoints   •   Familiar calibration only",
        fontsize=10,
    )
    for ax, pos, label in zip(
        axes, ("period", "answer"), ("Final category period", "Answer marker")
    ):
        ax.set_title(label, loc="left", weight="bold", fontsize=11, pad=9)
        ax.set(
            xlim=(-0.2, 11.2),
            ylim=(0.4, 0.8),
            xticks=range(12),
            yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
            xlabel="Block (zero-based)",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="y", color="#dde1e8")
        ax.axhline(363 / 588, color="#606470", ls=":", label="Native final accuracy")
        for k, text, color, marker in [
            ("direction", "Class-mean direction", "#006e77", "o"),
            ("ridge", "Ridge probe", "#b9560c", "s"),
            ("lens", "Frozen language head", "#6352ad", "^"),
        ]:
            y = [float(r["accuracy"]) for r in rows if r["method"] == k and r["position"] == pos]
            ax.plot(range(12), y, color=color, marker=marker, ms=4, lw=1.9, label=text)
        if pos == "period":
            ax.text(8, 0.744, "71.6%", ha="center", color="#006e77", weight="bold")
    fig.legend(
        *axes[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center", fontsize=9
    )
    fig.savefig("signed/residual-trace.png", dpi=150)


if __name__ == "__main__":
    plot()
