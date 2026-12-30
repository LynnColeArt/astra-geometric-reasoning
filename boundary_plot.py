"""Render the probe curves and causal contrasts on the same held-out graphs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from boundary_effects import read, ROOT


def plot():
    data = {
        (r["position"], int(r["block"])): r
        for r in read(ROOT / "probes.csv")
        if r["group"] == "held" and r["seed"] == "all" and r["separator"] == "dot"
    }
    swaps = {
        r["patch"]: r
        for r in read(ROOT / "effects.csv")
        if r["group"] == "held" and r["seed"] == "all" and r["sep"] == "dot"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(top=0.76, bottom=0.21, left=0.07, right=0.97, wspace=0.46)
    ink = "#152d47"
    blue = "#2968aa"
    orange = "#bd5327"
    teal = "#08766b"
    fig.text(0.035, 0.91, "What changes at the final period?", weight="bold", size=19, color=ink)
    fig.text(
        0.035,
        0.838,
        "3,072 verified proofs with withheld wording   /   Three frozen GPT-2 checkpoints   /   Identical category sequences under sign reversal",
        size=10.5,
        color=ink,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.set_axisbelow(True)
    a.set_title("Decoding from each block’s residual", loc="left", weight="bold", color=ink, pad=12)
    a.set_ylim(30, 102)
    a.set_yticks([30, 50, 70, 90, 100])
    a.yaxis.set_major_formatter(PercentFormatter(100))
    a.grid(axis="y", color="#d9e2eb")
    a.set_xticks(range(12))
    a.set_xlabel("Block (zero-based)", color=ink, labelpad=7)
    for metric, color in [("category", teal), ("sign", orange)]:
        for pos, style in [("final", "-"), ("earlier", "--")]:
            a.plot(
                range(12),
                [100 * float(data[pos, i][metric]) for i in range(12)],
                linestyle=style,
                color=color,
                marker="o" if pos == "final" else None,
                ms=4,
                lw=2.2,
                label=f"{metric.title()} · {pos}",
            )
    a.legend(frameon=False, ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    b.set_title("Accuracy after swapping residuals", loc="left", weight="bold", color=ink, pad=12)
    labels = {
        "shared": "Unchanged",
        "step1": "First period",
        "preceding": "Before each period",
        "answer": "Answer marker",
        "final": "Final period",
        "sign": "Every period",
        "full": "All positions",
    }
    b.set_yticks(range(len(labels)), labels.values())
    b.set_ylim(len(labels) - 0.5, -0.5)
    b.set_xlim(25, 76)
    b.set_xticks([30, 40, 50, 60, 70])
    b.xaxis.set_major_formatter(PercentFormatter(100))
    b.grid(axis="x", color="#d9e2eb")
    base = 100 * float(swaps["shared"]["answer"])
    b.axvline(base, ls=":", color=ink)
    for i, k in enumerate(labels):
        v = 100 * float(swaps[k]["answer"])
        color = orange if k in ("final", "sign") else blue
        b.plot([base, v], [i, i], color=color, alpha=0.45, lw=3)
        b.scatter(v, i, color=color, s=45, zorder=3)
        b.text(v + 1.3, i, f"{v:.1f}%", color=color, va="center", size=9)
    b.set_xlabel("Verdict scored against the original answer", color=ink, labelpad=7)
    fig.text(
        0.605,
        0.043,
        "The donor has the opposite sign. Swaps occur after block 7.",
        size=9,
        color=ink,
    )
    fig.savefig(ROOT / "boundary.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
