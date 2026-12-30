"""Withheld terminal constructions and matched frozen-adapter tests."""

from four_score import read, HELD
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def render():
    d = {
        (r["group"], r["arm"]): 100 * float(r["accuracy"])
        for r in read("summary")
        if r["seed"] == "all" and r["mode"] == "free"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(left=0.16, right=0.95, top=0.71, bottom=0.2, wspace=0.72)
    fig.text(
        0.035, 0.91, "Which changes help on unseen terminal rules?", fontsize=16, weight="bold"
    )
    fig.text(
        0.035,
        0.845,
        "Answer accuracy after free generation   •   64 graphs × 4 constructions × 4 counterfactuals × 3 checkpoints",
        fontsize=10,
    )
    a.set_title("All withheld constructions", loc="left", weight="bold", fontsize=11, pad=12)
    b.set_title("Combined adapter by construction", loc="left", weight="bold", fontsize=11, pad=12)
    arms = ["native", "output", "routing", "content", "both", "wide", "control", "global"]
    labels = [
        "Frozen",
        "Head output",
        "Query + key",
        "Value + output",
        "Combined",
        "Double rank",
        "Other heads",
        "All positions",
    ]
    a.set(yticks=range(8), yticklabels=labels, xlim=(45, 79), xticks=[50, 60, 70])
    a.invert_yaxis()
    for j, arm in enumerate(arms):
        val = d["held", arm]
        color = "#03716d" if arm == "both" else "#46587b"
        a.scatter(val, j, color=color, s=42, zorder=3)
        a.text(val + 1.4, j, f"{val:.1f}%", va="center", fontsize=9, color=color)
    b.set(
        yticks=range(4),
        yticklabels=["Conditional", "Relative clause", "Property first", "Exception"],
        xlim=(40, 105),
        xticks=[50, 60, 70, 80, 90, 100],
    )
    b.invert_yaxis()
    for j, g in enumerate(HELD):
        x, y = d[g, "native"], d[g, "both"]
        b.plot([x, y], [j, j], color="#b0b6c0", lw=2)
        b.scatter(
            x, j, color="#46587b", marker="x", s=50, zorder=3, label="Frozen" if not j else None
        )
        b.scatter(y, j, color="#03716d", s=42, zorder=3, label="Combined" if not j else None)
        b.text(y, j + 0.24, f"{y:.1f}%", ha="center", va="center", fontsize=9, color="#03716d")
    b.set_ylim(3.6, -0.4)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="x", color="#e4e7eb")
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=9)
    fig.savefig("adapter/grammar.png", dpi=145)


if __name__ == "__main__":
    render()
