"""Plot independent rescues and distinguish prefix replay from local changes."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from isolation_score import ROOT, SEEDS


def draw():
    with (ROOT / "summary.csv").open() as f:
        scores = {
            (r["seed"], r["test"], r["restore"]): 100 * float(r["answer"])
            for r in csv.DictReader(f)
            if r["group"] == "held" and r["mode"] == "free"
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.77, bottom=0.18, wspace=0.1)
    ink = "#19334b"
    fig.text(
        0.04,
        0.9,
        "Which traversal updates interfere with the verdict?",
        color=ink,
        size=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.835,
        "Correct verdicts on generated proofs   •   1,024 withheld trials per checkpoint   •   Polarity stays active",
        color=ink,
        size=11,
    )
    for ax, group, title in zip(
        axes, [["23887"], ["1701", "6019"]], ["BTR-23887", "BTR-1701 and BTR-6019"]
    ):
        ax.set_title(title, color=ink, loc="left", weight="bold")
        ax.set_xlim(49, 71)
        ax.set_xticks([50, 55, 60, 65, 70], [f"{n}%" for n in range(50, 71, 5)])
        ax.set_ylim(7.5, -0.5)
        ax.set_yticks(
            range(8),
            [
                "Shared heads",
                "Query",
                "Key",
                "Value",
                "Output",
                "Key + value",
                "All four",
                "Text handoff",
            ],
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.grid(axis="x", color="#d5dfea")
        for i in range(0, 8, 2):
            ax.axhspan(i - 0.5, i + 0.5, color="#f2f6fa", zorder=-1)
        for j, seed in enumerate(group):
            color = {"1701": "#2778a7", "6019": "#007867", "23887": "#b54c23"}[seed]
            x = [scores[seed, "retain", m] for m in ["-", "Q", "K", "V", "O", "KV", "QKVO"]] + [
                scores[seed, "replay", "QKVO"]
            ]
            y = [i + (j - 0.5) * 0.32 if len(group) > 1 else i for i in range(8)]
            ax.axvline(x[0], ls=":", color=color, alpha=0.55)
            ax.scatter(x, y, color=color, s=50, label=seed, zorder=3, marker=["o", "D"][j])
            if seed == "23887":
                for a, b in zip(x, y):
                    ax.text(a + 0.6, b, f"{a:.1f}", va="center", color=color, fontsize=9)
    axes[1].legend(loc="center left", frameon=False)
    fig.text(
        0.04,
        0.045,
        "Each row removes the named traversal update at the verdict. Text handoff also resets the later layers’ prefix states.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(ROOT / "restoration.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
