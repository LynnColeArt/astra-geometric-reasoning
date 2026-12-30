"""Show paired effectiveness for the four terminal grammars."""

from full_score import ROOT, records, HELD
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def render():
    data = {
        (r["group"], r["arm"]): r
        for r in records("summary.csv")
        if r["mode"] == "free" and r["seed"] == "all"
    }

    def rate(group, arm, metric):
        return float(data[group, arm][metric]) * 100

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 5.1), gridspec_kw={"width_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(left=0.162, right=0.965, bottom=0.20, top=0.72, wspace=0.56)
    fig.text(
        0.03, 0.915, "Four-head adaptation across the whole sequence", fontsize=16, weight="bold"
    )
    fig.text(
        0.03,
        0.848,
        "Free generation on withheld rules   •   64 graphs, four terminal constructions, three frozen checkpoints",
        fontsize=10,
    )
    arms = ["both", "full", "proof"]
    labels = ["Answer only", "Full pass", "Full pass + proof loss"]
    colors = ["#455878", "#08776c", "#b04d10"]
    left.set_title("All four constructions", loc="left", fontsize=11, weight="bold", pad=11)
    right.set_title("Correct proof and verdict", loc="left", fontsize=11, weight="bold", pad=11)
    left.set(
        yticks=[0, 1, 2],
        yticklabels=["Correct verdict", "Exact proof", "Both correct"],
        xlim=(0, 102),
        ylim=(2.58, -0.58),
    )
    right.set(
        yticks=range(4),
        yticklabels=["Conditional", "Relative clause", "Property first", "Exception"],
        xlim=(-3, 103),
        ylim=(3.5, -0.5),
    )
    for a, (arm, color, label) in enumerate(zip(arms, colors, labels)):
        for j, key in enumerate(("answer", "trace", "joint")):
            val = rate("held", arm, key)
            y = j + (a - 1) * 0.26
            left.barh(y, val, height=0.21, color=color, label=label if j == 0 else None)
            left.text(val + 1.4, y, f"{val:.1f}%", fontsize=9, va="center", color=color)
        for j, g in enumerate(HELD):
            val = rate(g, arm, "joint")
            right.scatter(val, j + (a - 1) * 0.19, s=40, color=color, marker=["o", "s", "D"][a])
    for ax in [left, right]:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4ea")
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.tick_params(length=0, pad=5, labelsize=9)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.025),
    )
    fig.savefig(ROOT / "comparison.png", dpi=140)


if __name__ == "__main__":
    render()
