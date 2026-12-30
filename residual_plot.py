"""Residual interchange and component effects in verdict logit units."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from residual_score import ROOT, read
import numpy as np

ink = "#183449"
red = "#b84421"
teal = "#00746e"
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
fig.subplots_adjust(left=0.075, right=0.98, bottom=0.23, top=0.74, wspace=0.24)
fig.text(
    0.06,
    0.90,
    "Property-first rules shift the verdict toward False at blocks 6 and 7",
    size=17,
    color=ink,
    weight="bold",
)
fig.text(
    0.06,
    0.83,
    "Mean change in True minus False logits for the queried edit from “forbidden” to “required”",
    size=12,
    color=ink,
)
x = np.arange(12)


def values(tag):
    return np.array(
        [
            [float(r[k]) for k in ["effect", "low", "high"]]
            for r in read(ROOT / "effects.csv")
            if r["patch"] == tag
        ]
    ).T


for ax, title in zip(axes, ["Answer residual after each block", "Separate component swaps"]):
    ax.set_title(title, loc="left", weight="bold", color=ink)
    ax.set_xticks(x)
    ax.axvspan(5.5, 7.5, color="#f5eadb")
    ax.axhline(0, color=ink, lw=1)
    ax.grid(axis="y", alpha=0.18)
    ax.set_xlabel("Block (zero-based)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
a, b = axes
v, lower, h = values("outgoing")
a.fill_between(x, lower, h, color=teal, alpha=0.17)
a.plot(x, v, "o-", color=teal, lw=2, ms=5)
a.axhline(values("input")[0, 0], color=red, ls="--", label="Full input edit")
a.legend(frameon=False, loc="lower left")
for offset, tag, c, label in [(-0.19, "att", ink, "Attention"), (0.19, "mlp", red, "MLP")]:
    v, lower, h = values(tag)
    b.bar(x + offset, v, 0.36, color=c, label=label)
    b.errorbar(x + offset, v, yerr=[v - lower, h - v], fmt="none", ecolor=c, capsize=2)
b.legend(frameon=False, loc="lower left")
fig.text(
    0.06,
    0.055,
    "365 verified proof pairs across three checkpoints. Shading and error bars show 95% graph-bootstrap intervals. Component effects overlap.",
    color=ink,
    size=10,
)
fig.savefig(ROOT / "residual.png", dpi=165)
