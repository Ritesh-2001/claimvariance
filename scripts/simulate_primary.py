"""Check the primary analysis on invented studies. No model or benchmark is used.

Each invented study has 68 questions, 6 systems and 6 splits. Questions differ in how much
splitting moves their scores, long answers cost more, and splits sometimes miss a sentence
and fall back to checking it whole. All settings are assumptions, not findings.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from claimvariance.primary import analyze, noise_ratio

STUDIES = 1000
# Average support (log odds), splitting strength, unevenness, split cost over check cost.
SCENARIOS = (
    (1.5, 0.6, 0.3, 1.0),
    (1.5, 1.2, 0.3, 1.0),
    (1.5, 1.5, 0.3, 1.0),
    (1.5, 1.5, 0.8, 1.0),
    (1.5, 2.5, 0.8, 1.0),
    (1.5, 1.5, 0.8, 0.2),
    (1.5, 1.5, 0.8, 3.0),
    (0.8, 0.9, 0.7, 0.46),  # like the second pilot, cost in tokens
    (0.8, 0.9, 0.7, 6.2),  # like the second pilot, cost in seconds
)


def simulate(n, level, strength, uneven, price, rng):
    present = np.arange(8) < rng.integers(3, 9, size=(n, 6, 1, 1))
    base = level + rng.normal(0, 0.7, (n, 1, 1, 1)) + rng.normal(0, 1.5, (n, 6, 1, 8))
    shift = strength * np.exp(rng.normal(0, uneven, (n, 1, 1, 1)))
    split = base + shift * rng.normal(size=(n, 6, 6, 8))
    missed = rng.random(split.shape) < 0.05
    p = 1 / (1 + np.exp(-np.where(missed, base, split)))
    size = present.sum(-1)
    mean = (p * present).sum(-1) / size
    check_var = (p * (1 - p) * present).sum(-1) / size**2
    cost = size * np.exp(rng.normal(0, 0.2, mean.shape))
    return mean, check_var, price * cost, cost * np.exp(rng.normal(0, 0.2, mean.shape))


def reference(scenario, rng, batches=10):
    """Large-sample ratio, in batches to limit memory."""
    total = np.zeros(4)
    for _ in range(batches):
        mean, check, b, c = simulate(10000, *scenario, rng)
        total += [mean.var(-1, ddof=1).mean(), check.mean(), b.mean(), c.mean()]
    return float(noise_ratio(total[0], total[1], total[2] / total[3]))


def run(index):
    scenario = SCENARIOS[index]
    truth = reference(scenario, np.random.default_rng([99, index]))
    rng = np.random.default_rng([20261228, index])
    results = [analyze(*simulate(68, *scenario, rng)) for _ in range(STUDIES)]
    covered = np.mean([r.low <= truth <= r.high for r in results])
    right = "re-split" if truth < 1 else "re-check"
    verdicts = [r.verdict for r in results]
    correct, similar = verdicts.count(right), verdicts.count("similar")
    unresolved = verdicts.count("unresolved")
    wrong = STUDIES - correct - similar - unresolved
    return (
        f"| {' | '.join(map(str, scenario))} | {truth:.3f} "
        f"| {np.mean([r.ratio for r in results]):.3f} | {covered:.1%} "
        f"| {np.mean([r.high - r.low for r in results]):.3f} "
        f"| {correct / STUDIES:.1%} | {similar / STUDIES:.1%} | {unresolved / STUDIES:.1%} | {wrong / STUDIES:.1%} |"
    )


def main():
    print(
        "| Support | Split strength | Unevenness | Cost ratio | Reference | Mean estimate | Coverage "
        "| Mean width | Correct | Similar | Unresolved | Wrong |\n" + "| --- " * 12 + "|"
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        print("\n".join(pool.map(run, range(len(SCENARIOS)))))


if __name__ == "__main__":
    main()
