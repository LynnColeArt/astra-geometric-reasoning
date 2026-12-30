"""Show the accuracy trade-off and sign readouts, without averaging away seed variation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from token_score import ROOT, read, SEEDS


def render():
    stats = {
        (r["arm"], r["seed"]): 100 * float(r["answer"])
        for r in read(ROOT / "summary.csv")
        if r["group"] == "held" and r["mode"] == "free"
    }
    probe = {
        (r["arm"], int(r["block"])): 100 * float(r["sign"])
        for r in read(ROOT / "probes.csv")
        if r["group"] == "held" and r["seed"] == "all"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.75, bottom=0.22, wspace=0.27)
    ink = "#172f49"
    fig.text(0.035, 0.90, "How should a proof end?", weight="bold", size=19, color=ink)
    fig.text(
        0.035,
        0.834,
        "GPT-2 BTR   /   64 graphs × 4 withheld constructions × 4 subject and sign conditions × 3 checkpoints",
        size=11,
        color=ink,
    )
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
    a.set_title(
        "Correct verdicts on generated proofs", weight="bold", color=ink, loc="left", pad=13
    )
    b.set_title("Sign decoded at the final boundary", weight="bold", color=ink, loc="left", pad=13)
    arms = ["period", "answer", "deduction", "terminal", "continuous", "feedback"]
    a.set_yticks(
        range(6),
        [
            "Ordinary period",
            "Answer control",
            "Deduction marker",
            "Terminal marker",
            "Continuous state",
            "Live deduction¹",
        ],
    )
    a.set_ylim(5.6, -0.6)
    a.set_xlim(43, 77)
    a.set_xticks(range(45, 76, 5), [f"{v}%" for v in range(45, 76, 5)])
    a.grid(axis="x", color="#dbe4ec")
    a.axhline(4.5, color="#a8bacb", ls=":")
    for i, arm in enumerate(arms):
        vals = [stats[arm, s] for s in SEEDS]
        a.plot([min(vals), max(vals)], [i, i], color="#97a8b8", lw=1.5)
        a.scatter(vals, [i] * 3, s=34, facecolors="white", edgecolors="#698097", zorder=3)
        v = stats[arm, "all"]
        a.scatter(v, i, marker="D", s=55, color="#007669", zorder=4)
        a.text(76.6, i, f"{v:.1f}%", ha="right", va="center", weight="bold", color=ink)
    b.set_ylim(44, 78)
    b.set_yticks(range(45, 76, 5), [f"{v}%" for v in range(45, 76, 5)])
    b.grid(axis="y", color="#dbe4ec")
    b.set_xticks(range(12))
    b.set_xlabel("Block (zero-based)", color=ink, labelpad=6)
    for arm, label, color, marker in [
        ("period", "Period", "#315988", "o"),
        ("deduction", "Deduction", "#95601a", "s"),
        ("terminal", "Terminal", "#007669", "D"),
        ("continuous", "Continuous", "#bd4c32", "^"),
    ]:
        b.plot(
            range(12),
            [probe[arm, i] for i in range(12)],
            color=color,
            marker=marker,
            ms=4,
            lw=2,
            label=label,
        )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.035,
        0.10,
        "Open circles show checkpoints. Diamonds show the pooled score.",
        size=9,
        color=ink,
    )
    fig.text(
        0.035,
        0.048,
        "¹ Only this row changes proof generation. Probes use verified proofs.",
        size=9,
        color=ink,
    )
    fig.savefig(ROOT / "token-comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    render()
