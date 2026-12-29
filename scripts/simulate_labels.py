"""Check the comparison with human labels on invented studies. No real label is used.

Each study has 68 questions, 6 systems and up to 8 sentences per answer. Some questions and
systems have more bad sentences, and the two methods make partly shared mistakes. All
settings are assumptions, not findings.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from claimvariance.agreement import balanced_accuracy, confusion, difference, estimate

STUDIES = 4000
# Set before looking at any output. The error limit leaves room for the slightly narrow
# interval already seen in the primary analysis.
MIN_COVERAGE, MAX_FALSE = 0.925, 0.075
# Skill of small claims and of whole sentences, strictness of small claims, and how much
# questions differ in difficulty.
SCENARIOS = (
    (1.5, 1.5, 0.0, 0.5, "almost no difference"),
    (1.5, 1.5, 0.0, 1.5, "almost no difference, uneven questions"),
    (1.8, 1.5, 1.0, 0.5, "small better and stricter"),
    (1.5, 2.0, 1.0, 1.0, "small worse and stricter"),
    (0.5, 0.5, 0.0, 1.0, "both weak"),
    (3.0, 3.3, 0.5, 1.0, "both strong"),
)


def simulate(n, small, whole, strict, uneven, rng):
    present = np.arange(8) < rng.integers(3, 9, size=(n, 6, 1))
    hard = rng.normal(0, uneven, (n, 1, 1))
    chance = -1.2 + rng.normal(0, 0.8, (n, 1, 1)) + np.linspace(-0.8, 0.8, 6)[:, None]
    bad = rng.random((n, 6, 8)) < 1 / (1 + np.exp(-chance))
    shared = rng.normal(0, 1.2, bad.shape) - hard
    side = np.where(bad, -1, 1)
    own = rng.normal(0, 0.6, (*bad.shape, 6)) + rng.normal(0, 0.6, bad.shape)[..., None]
    first = (side * small + shared - strict)[..., None] + own
    second = side * whole + shared + rng.normal(0, 0.8, bad.shape)
    place = np.broadcast_to(np.arange(n)[:, None, None], bad.shape)[present]
    support = [1 / (1 + np.exp(-x[present])) for x in (first, second[..., None])]
    return [confusion(p, bad[present], place) for p in support]


def run(index):
    *shape, note = SCENARIOS[index]
    big = simulate(60_000, *shape, np.random.default_rng([99, index]))
    level, other = (balanced_accuracy(c.sum(0)) for c in big)
    truth = level - other
    rng = np.random.default_rng([20261229, index])
    hits = np.zeros((STUDIES, 4))
    for i in range(STUDIES):
        a, b = simulate(68, *shape, rng)
        one, gap = estimate(balanced_accuracy, a), difference(balanced_accuracy, a, b)
        wrong = gap.excludes_zero and gap.value * truth < 0
        hits[i] = (
            one.low <= level <= one.high,
            gap.low <= truth <= gap.high,
            gap.excludes_zero and not wrong,
            gap.high - gap.low,
        )
        if wrong:
            hits[i, 2] = -1
    cover, cover_gap = hits[:, 0].mean(), hits[:, 1].mean()
    right, wrong = (hits[:, 2] == 1).mean(), (hits[:, 2] == -1).mean()
    passed = min(cover, cover_gap) >= MIN_COVERAGE and wrong <= MAX_FALSE
    return (
        f"| {note} | {level:.3f} | {truth:+.4f} | {cover:.1%} | {cover_gap:.1%} "
        f"| {hits[:, 3].mean():.3f} | {right:.1%} | {wrong:.1%} "
        f"| {'yes' if passed else 'NO'} |"
    )


def main():
    print(
        "| Scenario | Balanced accuracy | True difference | Coverage, level "
        "| Coverage, difference | Mean width | Right method | Wrong method | Within limits |\n"
        + "| --- " * 9
        + "|"
    )
    with ProcessPoolExecutor(max_workers=6) as pool:
        print("\n".join(pool.map(run, range(len(SCENARIOS)))))
    print(f"\n{STUDIES} studies per row. Coverage is known to about ±0.7 points.")


if __name__ == "__main__":
    main()
