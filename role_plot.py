"""Show matched verdict differences in the checkpoint with strong key interference."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from role_score import ROOT


def plot():
    with (ROOT / "contrasts.csv").open() as f:
        d = {
            r["role"]: [100 * float(r[k]) for k in ("delta", "low", "high")]
            for r in csv.DictReader(f)
            if r["contrast"] == "vs_none" and r["seed"] == "23887" and r["mode"] == "free"
        }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.77, bottom=0.16, wspace=0.66)
    ink = "#18364a"
    fig.text(
        0.035,
        0.91,
        "Where does restoring attention keys change the verdict?",
        size=18,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.035,
        0.845,
        "BTR-23887   /   1,024 withheld trials   /   Change in verdict accuracy from 54.00%, in percentage points",
        size=11,
        color=ink,
    )
    for ax, title, labels in zip(
        axes,
        ["By semantic role", "Inside the generated proof"],
        [
            dict(
                facts="Subject facts",
                rules="Intermediate rules",
                positive="Positive rule",
                negative="Negative rule",
                question="Question",
                newline="Newline",
                proof="Proof",
                answer="Answer marker",
                all="All positions",
            ),
            dict(
                categories="Category tokens",
                periods="All periods",
                first_category="First category",
                middle_categories="Middle categories",
                last_category="Last category",
                last_period="Final period",
                earlier_periods="Earlier periods",
                last_item="Last item",
                proof="Whole proof",
            ),
        ],
    ):
        ax.set_title(title, weight="bold", color=ink, loc="left", pad=10)
        ax.set_yticks(range(len(labels)), labels.values())
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(-2, 13)
        ax.set_xticks(range(-2, 13, 2))
        ax.grid(axis="x", color="#dce5ed")
        ax.axvline(0, color=ink, linewidth=0.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=ink)
        for i, k in enumerate(labels):
            v, lo, hi = d[k]
            color = "#087b70" if k in ("proof", "all") else "#225c96"
            ax.plot([lo, hi], [i, i], color=color, lw=2)
            ax.scatter(v, i, s=43, color=color, zorder=3)
            ax.text(hi + 0.32, i, f"{v:+.2f}", va="center", color=color, size=9)
    fig.text(
        0.035,
        0.04,
        "Intervals use 10,000 paired graph resamples. The proof breakdown is exploratory. Each intervention uses the same generated tokens.",
        size=10,
        color=ink,
    )
    fig.savefig(ROOT / "key-roles.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    plot()
