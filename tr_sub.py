"""Transfer the BTR panels without tuning. TR's first output is a successor."""

from substitute import run

if __name__ == "__main__":
    for seed in ("1701", "6019", "23887"):
        run("primary", 64, seed, ["native", "block", "first", "foil", "random"], "TR")
