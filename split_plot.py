"""Render held-out rates for autonomous generation and sign scoring."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from split_score import records, ROOT


def render():
    scores = {
        (r["group"], r["mode"], r["arm"]): r for r in records("summary.csv") if r["seed"] == "all"
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.1, 1]})
    ink = "#182d45"
    arms = ["native", "traversal", "polarity", "combined", "handoff", "joint", "previous"]
    names = [
        "Frozen",
        "Traversal",
        "Polarity",
        "Shared heads",
        "Text handoff",
        "Joint · rank 2",
        "Prior joint · rank 1",
    ]
    fig.subplots_adjust(top=0.74, bottom=0.15, left=0.145, right=0.97, wspace=0.46)
    fig.text(
        0.025,
        0.91,
        "Four attention heads, two independent objectives",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.025,
        0.84,
        "3,072 withheld trials per system   /   64 graphs × 4 constructions × 4 subject and sign combinations × 3 checkpoints",
        fontsize=11,
        color=ink,
    )
    for ax, labels, title in [
        (a, names, "All withheld constructions"),
        (
            b,
            ["Conditional", "Relative clause", "Property first", "Without exception"],
            "Shared heads by construction",
        ),
    ]:
        ax.set_title(title, loc="left", color=ink, pad=14, weight="bold")
        ax.set_xlim(0, 102)
        ax.set_xticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dae3ea")
        ax.set_axisbelow(True)
        ax.axvline(50, ls=":", color="#99aabc")
        for i in range(len(labels)):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f3f7fb", zorder=-1)
    for k, label, color, marker, offset in [
        ("trace", "Exact proof", "#2367ab", "o", -0.18),
        ("answer", "Correct verdict", "#b34919", "D", 0),
        ("joint", "Both correct", "#008072", "s", 0.18),
    ]:
        for ax, entries in [
            (a, [("held", arm) for arm in arms]),
            (
                b,
                [
                    (g, "combined")
                    for g in ["conditional", "relative", "property_first", "exception"]
                ],
            ),
        ]:
            x = [100 * float(scores[g, "free", arm][k]) for g, arm in entries]
            ax.scatter(
                x,
                [i + offset for i in range(len(x))],
                color=color,
                s=44,
                marker=marker,
                label=label,
                zorder=3,
            )
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(ROOT / "composition.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
