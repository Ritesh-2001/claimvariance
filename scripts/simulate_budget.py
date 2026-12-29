"""Check the held-out budget test on invented studies. No real score or label is used.

The truth is the ratio of average errors, and the average human error difference, over many
fresh studies of the same kind. All settings are assumptions, not findings.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from claimvariance.budget import (
    BUDGETS,
    DIVISIONS,
    MAIN,
    PRICES,
    divide,
    jackknife,
    judge,
    prepare,
)

STUDIES, TRUTH = 720, 12000
WORKERS = 6
MIN_COVERAGE = 0.925  # set before the first run
TASK = np.array(["qa"] * 39 + ["summary"] * 29)
# Spread between questions, splitting noise, checking noise, bias against people, split cost.
SCENARIOS = (
    (0.15, 0.08, 0.15, 0.05, 0.45, "like the primary result, cost in tokens"),
    (0.15, 0.08, 0.15, 0.05, 5.4, "like the primary result, cost in seconds"),
    (0.05, 0.08, 0.15, 0.05, 0.45, "questions alike"),
    (0.15, 0.15, 0.10, 0.10, 0.45, "noisy splits, more bias"),
)
CELLS = {
    "main": (PRICES.index(MAIN[0]), BUDGETS.index(MAIN[1])),
    "price 5, budget 3": (PRICES.index(5), BUDGETS.index(3.0)),
    "free questions, budget 3": (0, BUDGETS.index(3.0)),
    "price 1, budget 1": (PRICES.index(1), BUDGETS.index(1.0)),
}


def simulate(question, split, check, bias, price, rng):
    system = np.linspace(-0.08, 0.08, 6)[:, None]
    base = 0.6 + system + rng.normal(0, 0.05, (68, 1, 1)) + rng.normal(0, question, (68, 6, 1))
    uneven = np.exp(rng.normal(0, 0.5, (68, 1, 1)))
    mean = np.clip(base + split * uneven * rng.normal(size=(68, 6, 6)), 0, 1)
    size = np.exp(rng.normal(0, 0.4, mean.shape))
    tilt = bias * np.linspace(1, -1, 6)
    human = np.clip(base[..., 0] + tilt + rng.normal(0, 0.15, (68, 6)), 0, 1)
    noise = np.minimum(check**2 * uneven / uneven.mean(), 1) * np.ones_like(mean)
    return prepare(mean, noise, human, price * size, size, TASK)


def work(job):
    index, part, kind = job
    *shape, _ = SCENARIOS[index]
    rng = np.random.default_rng([20261229, index, part, kind == "truth"])
    out = []
    for _ in range((TRUTH if kind == "truth" else STUDIES) // WORKERS):
        panel, halves = (
            simulate(*shape, rng),
            divide(TASK, 20 if kind == "truth" else DIVISIONS, rng),
        )
        found = judge(panel, halves)
        if kind == "truth":
            out.append((found.evaluator, found.human))
        else:
            out.append((found.ratio, *jackknife(panel, halves)))
    return out


def main():
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [
            (i, p, k)
            for i in range(len(SCENARIOS))
            for k in ("truth", "study")
            for p in range(WORKERS)
        ]
        results = dict(zip(jobs, pool.map(work, jobs), strict=True))
    print(
        "| Scenario | Setting | True ratio | Mean estimate | Coverage, ratio | Mean width | Coverage, human difference | Within limits |"
    )
    print("| --- " * 8 + "|")
    for i, scenario in enumerate(SCENARIOS):
        truth, studies = (
            [row for p in range(WORKERS) for row in results[i, p, k]]
            for k in ("truth", "study")
        )
        evaluator, human = (np.mean([t[a] for t in truth], axis=0) for a in (0, 1))
        for name, (p, b) in CELLS.items():
            cell = 0, p, b
            ratio = evaluator[cell] / evaluator[1, p, b]
            gap = human[cell] - human[1, p, b]
            limits = np.array([[*s[1][:, *cell], *s[2][:, *cell]] for s in studies])
            covers = np.mean((limits[:, 0] - 1e-12 <= ratio) & (ratio <= limits[:, 1] + 1e-12))
            covers_gap = np.mean((limits[:, 2] - 1e-12 <= gap) & (gap <= limits[:, 3] + 1e-12))
            passed = min(covers, covers_gap) >= MIN_COVERAGE
            print(
                f"| {scenario[-1]} | {name} | {ratio:.3f} | {np.mean([s[0][cell] for s in studies]):.3f} "
                f"| {covers:.1%} | {np.mean(limits[:, 1] - limits[:, 0]):.3f} | {covers_gap:.1%} "
                f"| {'yes' if passed else 'NO'} |"
            )
    print(f"\n{STUDIES} studies per row. Coverage is known to about ±1.6 points.")


if __name__ == "__main__":
    main()
