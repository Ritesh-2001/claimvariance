"""Check the planned analysis on invented data. No model or benchmark is used.

Each answer has 3 to 8 sentences. Splitting shifts every sentence's support probability,
and checking draws a verdict from it. All settings here are assumptions, not findings.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from claimvariance.components import bootstrap_split_share, from_probabilities

SYSTEMS = 6
REPS = 400
SHIFTS = (0.8, 1.5, 2.2, 3.0)


def simulate(n, splits, shift, rng):
    present = np.arange(8) < rng.integers(3, 9, size=(n, SYSTEMS, 1, 1))
    logit = 1.5 + rng.normal(0, 0.7, (n, 1, 1, 1)) + rng.normal(0, 1.5, (n, SYSTEMS, 1, 8))
    logit = logit + rng.normal(0, shift, (n, SYSTEMS, splits, 8))
    p = 1 / (1 + np.exp(-logit))
    size = present.sum(-1)
    return (p * present).sum(-1) / size, (p * (1 - p) * present).sum(-1) / size**2


def scenario(index):
    rng = np.random.default_rng([20261228, index])
    shift, rows = SHIFTS[index], []
    truth = from_probabilities(
        *simulate(20000, 6, shift, np.random.default_rng([123, index]))
    ).split_share
    for n, splits in ((34, 6), (68, 3), (68, 6)):
        estimates, widths, hits = [], [], 0
        for _ in range(REPS):
            data = simulate(n, splits, shift, rng)
            low, high = bootstrap_split_share(*data, rng, draws=500)
            estimates.append(from_probabilities(*data).split_share)
            widths.append(high - low)
            hits += low <= truth <= high
        rows.append(
            f"| {truth:.1%} | {n} | {splits} | {np.mean(estimates):.1%} | {hits / REPS:.1%} "
            f"| {np.mean(widths) * 100:.1f} points |"
        )
    return rows


def main():
    print(
        "| Monte Carlo reference | Questions | Splits | Mean estimate | Coverage | Mean width |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    with ProcessPoolExecutor(max_workers=len(SHIFTS)) as pool:
        for rows in pool.map(scenario, range(len(SHIFTS))):
            print("\n".join(rows))


if __name__ == "__main__":
    main()
