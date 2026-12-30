"""Small multiples of causal effects, same color scale throughout."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from headroles_score import ROOT, read

rows = list(read(ROOT / "effects.csv"))
radius = float(rows[0]["sim_high"]) - float(rows[0]["effect"])
table = {(r["block"], r["operation"], r["role"], r["head"]): float(r["effect"]) for r in rows}
roles = list(dict.fromkeys(r["role"] for r in rows))[:14]
labels = [
    "Queried sign",
    "Queried category",
    "Queried frame",
    "Distractor sign",
    "Distractor category",
    "Distractor frame",
    "Implications",
    "Subject facts",
    "Question",
    "Earlier categories",
    "Earlier periods",
    "Final category",
    "Final period",
    "Answer",
]
ink = "#172d40"
cmap = LinearSegmentedColormap.from_list(
    "signed", ["#a33016", "#ee8451", "#f4f6f7", "#58aeae", "#006965"]
)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
fig.subplots_adjust(left=0.155, right=0.97, top=0.82, bottom=0.15, hspace=0.32, wspace=0.08)
fig.text(
    0.04,
    0.93,
    "The largest shifts come from the end of the proof",
    weight="bold",
    size=19,
    color=ink,
)
fig.text(
    0.04,
    0.88,
    "Change in True minus False logits after replacing one head’s signal for one token role",
    color=ink,
    size=12,
)
for i, b in enumerate("67"):
    for j, op in enumerate("KVO"):
        a = axes[i, j]
        val = np.array([[table[b, op, role, str(h)] for h in range(12)] for role in roles])
        im = a.imshow(val, aspect="auto", vmin=-0.032, vmax=0.032, cmap=cmap)
        a.set_yticks(range(14), labels if j == 0 else [""] * 14)
        a.set_xticks(range(12))
        a.tick_params(length=0, labelsize=8.5, colors=ink)
        a.set_title(
            "Block " + b + "   /   " + ["Keys", "Values", "Output contributions"][j],
            color=ink,
            weight="bold",
            size=11,
        )
        for r, h in zip(*np.where(abs(val) > radius)):
            a.text(h, r, "•", color="white", ha="center", va="center", size=13)
        for spine in a.spines.values():
            spine.set_visible(False)
        for r in [5.5, 8.5, 10.5, 12.5]:
            a.axhline(r, color="white", lw=1.25)
fig.colorbar(
    im,
    cax=fig.add_axes([0.155, 0.066, 0.28, 0.017]),
    orientation="horizontal",
    ticks=[-0.03, -0.015, 0, 0.015, 0.03],
)
fig.text(
    0.48,
    0.063,
    "Columns are head indices. White dots mark effects outside the simultaneous 95% band.",
    size=9,
    color=ink,
)
fig.savefig(ROOT / "headroles.png", dpi=165)
