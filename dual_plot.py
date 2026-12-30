"""Compare realized verdicts and the first point of failure in autonomous proofs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dual_score import ROOT, read


def render():
    scores = {
        (r["arm"], r["mode"], r["mask"]): r
        for r in read(ROOT / "summary.csv")
        if r["group"] == "held" and r["seed"] == "all"
    }
    failures = {
        (r["arm"], r["mode"]): r
        for r in read(ROOT / "first_error.csv")
        if r["group"] == "held" and r["seed"] == r["depth"] == "all"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.1), gridspec_kw=dict(width_ratios=[1.08, 1]))
    fig.subplots_adjust(top=0.73, bottom=0.21, left=0.155, right=0.972, wspace=0.44)
    ink = "#18334d"
    fig.text(
        0.03,
        0.90,
        "When does the model decide the proof is complete?",
        color=ink,
        size=18,
        weight="bold",
    )
    fig.text(
        0.03,
        0.828,
        "3,072 trials per condition   /   Withheld grammar   /   64 graphs × 4 constructions × 4 subject and sign assignments × 3 checkpoints",
        size=10,
        color=ink,
    )
    names = ["Shared · direct", "Shared · preview", "Isolated · direct", "Isolated · preview"]
    arms = [
        ("shared", "direct"),
        ("shared", "preview"),
        ("isolated", "direct"),
        ("isolated", "preview"),
    ]
    for ax in [a, b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=ink)
        ax.set_axisbelow(True)
        ax.set_ylim(3.55, -0.55)
        ax.axhline(1.5, color="#aebdcb", ls=":")
        ax.grid(axis="x", color="#dde6ed")
    a.set_yticks(range(4), names)
    a.set_title("Autonomous outcomes", weight="bold", loc="left", color=ink, pad=12)
    a.set_xlim(40, 95)
    a.set_xticks(range(40, 96, 10), [f"{n}%" for n in range(40, 96, 10)])
    for j, (metric, label, color, marker) in enumerate(
        [
            ("trace", "Exact proof", "#126a9c", "o"),
            ("answer", "Verdict", "#08776c", "D"),
            ("joint", "Both", "#84449d", "s"),
        ]
    ):
        x = [
            100 * float(scores[arm, mode, "both" if arm == "isolated" else "none"][metric])
            for arm, mode in arms
        ]
        a.scatter(x, range(4), color=color, marker=marker, s=53, label=label)
        for i, v in enumerate(x):
            a.text(v, i - 0.17, f"{v:.1f}", color=color, ha="center", size=9)
    b.set_yticks(range(4), ["Direct", "Preview", "Direct", "Preview"])
    b.set_title("First error per 100 proofs", weight="bold", loc="left", color=ink, pad=12)
    left = [0] * 4
    for metric, label, color in [
        ("traversal", "Traversal", "#607b91"),
        ("premature_stop", "Early stop", "#ad5a14"),
        ("missed_stop", "Missed stop", "#92385a"),
    ]:
        vals = [100 * int(failures[k][metric]) / int(failures[k]["n"]) for k in arms]
        b.barh(range(4), vals, left=left, label=label, color=color, height=0.48)
        for i, v in enumerate(vals):
            if v > 2.6:
                b.text(
                    left[i] + v / 2, i, f"{v:.1f}", ha="center", va="center", color="white", size=9
                )
        left = [x + y for x, y in zip(left, vals)]
    b.set_xlim(0, max(left) * 1.12)
    for ax in (a, b):
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=3,
            frameon=False,
            fontsize=9,
            columnspacing=1.2,
            handletextpad=0.5,
        )
    fig.savefig(ROOT / "dual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
