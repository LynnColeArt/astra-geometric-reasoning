"""Plot decision coverage and unconditional proof and verdict success."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stop_score import ROOT, read


def plot():
    scores = {
        r["arm"]: r
        for r in read(ROOT / "summary.csv")
        if r["group"] == "held" and r["seed"] == "all"
    }
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.5))
    fig.subplots_adjust(left=0.17, right=0.982, top=0.69, bottom=0.20, wspace=0.16)
    ink = "#16334c"
    fig.text(
        0.03,
        0.89,
        "Stopping at a verified endpoint recovers 467 exact proofs",
        size=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.03,
        0.803,
        "3,072 withheld trials per policy   /   Same token stream and polarity model   /   Abstentions count as failures",
        size=11,
        color=ink,
    )
    for i, (ax, k, title) in enumerate(
        zip(
            axes,
            ["valid", "trace", "answer", "joint"],
            ["Coverage", "Exact proof", "Correct verdict", "Both correct"],
        )
    ):
        ax.set_title(title, loc="left", color=ink, weight="bold")
        ax.set_ylim(3.5, -0.5)
        ax.set_xlim(0, 114)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_yticks(
            range(4),
            ["Learned", "Graph oracle", "Trajectory-trained", "Hybrid"] if i == 0 else [""] * 4,
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce6ec")
        for j, a in enumerate(["learned", "oracle", "trajectory", "hybrid"]):
            x = 100 * float(scores[a][k])
            ax.barh(j, x, height=0.5, color=["#356592", "#00786b", "#ae5424", "#00786b"][j])
            ax.text(
                x - 2, j, f"{x:.1f}", va="center", ha="right", size=10, color="white", weight="bold"
            )
    fig.text(
        0.03,
        0.045,
        "The hybrid uses the graph while the proof is valid and falls back to the trajectory-trained gate when the chain goes off course.",
        color=ink,
        size=10,
    )
    fig.savefig(ROOT / "termination.png", dpi=145)


if __name__ == "__main__":
    plot()
