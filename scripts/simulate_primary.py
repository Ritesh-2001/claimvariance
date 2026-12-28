"""Check the primary analysis on invented studies. No model or benchmark is used.

Each invented study has 68 questions, 6 systems and 6 splits. Questions differ in how much
splitting moves their scores, long answers cost more, and splits sometimes miss a sentence
and fall back to checking it whole. All settings are assumptions, not findings.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from claimvariance.primary import MARGIN, analyze, noise_ratio, stress_missing

STUDIES, BOUNDARY_STUDIES = 2000, 20000  # boundary error rates need more precision
# Limits set before looking at the output of this version.
MIN_COVERAGE, MAX_FALSE = 0.925, 0.05
PILOT = (0.8, 0.9, 0.7)  # reproduces the second pilot's noise
# Average support (log odds), splitting strength and unevenness between questions. Then the
# cost of a split over a check, or "=x" to choose the cost that makes the true ratio x.
SCENARIOS = (
    ((1.5, 0.6, 0.3), 1.0, ""),
    ((1.5, 1.2, 0.3), 1.0, ""),
    ((1.5, 1.5, 0.3), 1.0, ""),
    ((1.5, 1.5, 0.8), 1.0, ""),
    ((1.5, 2.5, 0.8), 1.0, ""),
    ((1.5, 1.5, 0.8), 0.2, ""),
    ((1.5, 1.5, 0.8), 3.0, ""),
    (PILOT, 0.46, "pilot, tokens"),
    (PILOT, 6.2, "pilot, seconds"),
    (PILOT, "=1", "exactly equal"),
    (PILOT, f"={MARGIN}", "on the lower margin"),
    (PILOT, f"={1 / MARGIN}", "on the upper margin"),
    (PILOT, "=0.93", "just inside the margin"),
    (PILOT, "=0.87", "just outside the margin"),
    (PILOT, 0.46, "pilot, 3 noisiest missing"),
    (PILOT, 0.46, "pilot, 3 noisiest missing, stress-tested"),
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


def reference(shape, price, rng, batches=20):
    """Large-sample ratio and split price, in batches to limit memory."""
    total = np.zeros(4)
    for _ in range(batches):
        mean, check, b, c = simulate(10000, *shape, 1.0, rng)
        total += [mean.var(-1, ddof=1).mean(), check.mean(), b.mean(), c.mean()]
    split, check, unit = total[0], total[1], total[2] / total[3]
    if isinstance(price, str):
        target, low, high = float(price[1:]), 0.0, 50.0
        for _ in range(60):  # the ratio rises with the price, so bisect
            price = (low + high) / 2
            above = noise_ratio(split, check, price * unit) > target
            low, high = (low, price) if above else (price, high)
        return target, price
    return float(noise_ratio(split, check, price * unit)), price


def run(index):
    shape, price_rule, note = SCENARIOS[index]
    truth, price = reference(shape, price_rule, np.random.default_rng([99, index]))
    rng = np.random.default_rng([20261228, index])
    studies = BOUNDARY_STUDIES if isinstance(price_rule, str) else STUDIES
    method = stress_missing if "stress" in note else analyze
    results = []
    for _ in range(studies):
        data = simulate(68, *shape, price, rng)
        if "missing" in note:
            noise = data[0].var(-1, ddof=1).mean(1) + data[1].mean((1, 2))
            data[0][np.argsort(noise)[-3:]] = np.nan
        results.append(method(*data))

    def share(test):
        return sum(map(test, results)) / studies

    right = "re-split" if truth < 1 else "re-check" if truth > 1 else None
    inside = MARGIN < truth < 1 / MARGIN
    covered = share(lambda r: r.low <= truth <= r.high)
    error = 1.96 * (covered * (1 - covered) / studies) ** 0.5
    wrong_way = share(lambda r: r.direction not in (right, "unresolved"))
    wrong_size = share(lambda r: r.size() == ("meaningful" if inside else "similar"))
    if truth in (MARGIN, 1 / MARGIN):  # on the line, either firm answer is a mistake
        wrong_size = share(lambda r: r.size() != "unresolved")
    passed = covered >= MIN_COVERAGE and max(wrong_way, wrong_size) <= MAX_FALSE
    return (
        f"| {', '.join(map(str, shape))} | {price:.2f} | {note} | {truth:.3f} "
        f"| {np.mean([r.ratio for r in results]):.3f} | {covered:.1%} ± {error:.1%} "
        f"| {np.mean([r.high - r.low for r in results]):.3f} "
        f"| {share(lambda r: r.direction == right):.1%} | {wrong_way:.1%} "
        f"| {share(lambda r: r.size() == 'similar'):.1%} "
        f"| {share(lambda r: r.size() == 'meaningful'):.1%} | {wrong_size:.1%} "
        f"| {'yes' if passed else 'NO'} |"
    )


def main():
    print(
        "| Setting | Split price | Note | True ratio | Mean estimate | Coverage | Mean width "
        "| Right direction | Wrong direction | Similar | Meaningful | Wrong size | Within limits "
        "|\n" + "| --- " * 13 + "|"
    )
    with ProcessPoolExecutor(max_workers=6) as pool:
        print("\n".join(pool.map(run, range(len(SCENARIOS)))))
    print(f"\n{STUDIES} studies per row, {BOUNDARY_STUDIES} where the true ratio was chosen.")
    print("± is the 95% simulation error of the coverage.")


if __name__ == "__main__":
    main()
