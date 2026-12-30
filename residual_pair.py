"""Exploratory test of blocks selected in the individual sweep."""

from residual_run import run, SEEDS

if __name__ == "__main__":
    for seed in SEEDS:
        run(seed, followup=True)
