"""Freeze first-token routing for evaluation on random intact quartets."""

from substitute import run

if __name__ == "__main__":
    for split, n in [("primary", 128), ("depth", 128), ("language", 64)]:
        for seed in ("1701", "6019", "23887"):
            run(split, n, seed, ["native", "block", "first", "foil", "random", "zero"])
