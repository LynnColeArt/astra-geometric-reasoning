"""Signed intervention effects by construction."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from routing_score import ROOT, read, GRAMMARS
import numpy as np

rows = {(r["group"], r["role"], r["patch"]): r for r in read(ROOT / "effects.csv")}
ink = "#173247"
teal = "#067b74"
orange = "#b54226"
fig, ax = plt.subplots(figsize=(12.5, 5.9))
fig.subplots_adjust(left=0.21, right=0.98, top=0.73, bottom=0.16)
ax.set(xlim=(-0.5, 3.5), ylim=(8.5, -0.5))
ax.axis("off")
fig.text(0.035, 0.91, "Which sign changes the verdict?", size=20, color=ink, weight="bold")
fig.text(
    0.035,
    0.85,
    "Mean change in True minus False logits when a rule changes from negative to positive",
    size=12,
    color=ink,
)
for i, g in enumerate(GRAMMARS[:4]):
    ax.text(
        i,
        -0.78,
        ["Conditional", "Relative", "Property first", "Exception"][i],
        ha="center",
        weight="bold",
        color=ink,
        size=12,
    )
    for j, (name, tag) in enumerate(
        zip(
            [
                "Queried rule",
                "Distractor rule",
                "Terminal residual",
                "Four outputs",
                "Head 5",
                "Head 7",
                "Head 9",
                "Head 10",
                "Control outputs",
            ],
            ["input", "input", "terminal", "Oall", "O5", "O7", "O9", "O10", "Ocontrol"],
        )
    ):
        if i == 0:
            ax.text(
                -0.57,
                j,
                name,
                ha="right",
                va="center",
                color=ink,
                size=11,
                weight="bold" if j < 2 else "normal",
            )
        r = rows[g, "distractor" if j == 1 else "query", tag]
        v = float(r["effect"])
        color = teal if v > 0 else orange
        ax.add_patch(
            plt.Rectangle(
                (i - 0.49, j - 0.46),
                0.98,
                0.92,
                facecolor=color,
                alpha=0.045 + 0.87 * np.sqrt(abs(v) / 11),
            )
        )
        ax.text(
            i,
            j,
            f"{v:+.3f}",
            ha="center",
            va="center",
            color="white" if abs(v) > 3 else color,
            size=11,
        )
ax.axhline(1.5, color=ink, lw=1)
fig.text(
    0.035,
    0.078,
    "Below the line, only the indicated activations come from the queried-rule edit. Each patch starts from the original recipient.",
    size=10,
    color=ink,
)
fig.text(
    0.035,
    0.036,
    "Teal pushes toward True. Orange pushes toward False. Effects overlap and cannot be added.",
    size=10,
    color=ink,
)
fig.savefig(ROOT / "routing.png", dpi=165)
