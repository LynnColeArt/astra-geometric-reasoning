"""Render the verified-pair diagnostics and substitution effects."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from factorial_score import ROOT, read

ink = "#172D40"
teal = "#007F78"
orange = "#BA4B24"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.subplots_adjust(left=0.055, right=0.975, bottom=0.23, top=0.76, wspace=0.32)
fig.text(0.05, 0.91, "Where verified deductions lose their sign", weight="bold", size=20)
fig.text(
    0.05,
    0.85,
    "GPT-2 124M   /   3 frozen checkpoints   /   64 graphs   /   4 withheld constructions",
    size=11,
)
for ax in axes:
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 25))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="y", color="#dee6ea")
    ax.set_axisbelow(True)
a, b, c = axes
a.set_title("Exact proof and correct verdict", loc="left", weight="bold")
for i, r in enumerate(
    r for r in read(ROOT / "summary.csv") if r["group"] == "held" and r["seed"] == "all"
):
    v = 100 * float(r["joint"])
    a.bar(i, v, width=0.65, color=[ink, ink, teal, teal][i])
    a.text(i, v + 2, f"{v:.1f}%", ha="center")
a.set_xticks(range(4), ["Both\nlearned", "Rule\nstop", "Rule\nsign", "Both\nrules"])
b.set_title("Sign probe at Answer", loc="left", weight="bold")
for group, color, label in [
    ("success", teal, "Correct verdict"),
    ("failure", orange, "Incorrect verdict"),
]:
    vals = [
        100 * float(r["balanced"])
        for r in read(ROOT / "diagnostics.csv")
        if r["group"] == "held" and r["outcome"] == group and r["site"] == "answer"
    ]
    b.plot(range(12), vals, "o-", ms=4, lw=2, color=color, label=label)
b.axvline(8, ls=":", color=ink)
b.set_xticks([0, 2, 4, 6, 8, 10, 11])
b.set_xlabel("Block (zero-based)")
b.legend(frameon=False, fontsize=9, loc="upper left")
c.set_title("Verified sign reversals", loc="left", weight="bold")
for i, r in enumerate(
    r
    for r in read(ROOT / "paired.csv")
    if r["method"] == "deployed"
    and r["group"] in ["conditional", "relative", "property_first", "exception"]
):
    c.bar(
        i - 0.17,
        100 * float(r["ranking"]),
        width=0.34,
        color=ink,
        label="Correct order" if i == 0 else None,
    )
    c.bar(
        i + 0.17,
        100 * int(r["both_right"]) / int(r["n"]),
        width=0.34,
        color=teal,
        label="Both correct" if i == 0 else None,
    )
c.set_xticks(range(4), ["If…then", "Relative", "Property\nfirst", "Exception"], fontsize=9)
c.legend(frameon=False, ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15))
fig.text(
    0.05,
    0.055,
    "Left   All 3,072 trials, counting abstentions as misses.     Center   Sign-balanced accuracy on 2,927 verified proofs.     Right   1,461 pairs with both proofs verified.",
    size=9,
)
fig.savefig(ROOT / "factorial.png", dpi=170)
