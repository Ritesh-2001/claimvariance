"""Check the normal approximation behind wrong-winner chances. Opens no human labels.

Simulates reruns from the saved main-run scores: each answer draws saved splits at random
and every sentence draws its verdicts. For each system pair it then compares how often the
gap falls below a threshold with the normal formula. Thresholds sit up to two standard
deviations either side of the average gap, so they cover pairs of any closeness.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import erf
from pathlib import Path

import numpy as np
from analyze_labels import LOCAL, load_scores

from claimvariance.data import load_answers

RERUNS = 20000
LIMIT = 0.02  # largest error in a probability, set before the first run
STEPS = (-2, -1, -0.5, 0, 0.5, 1, 2)
# Splits and checks for each design.
JOBS = [(m, d) for m in ("small", "self_contained") for d in ((1, 1), (2, 1), (1, 2), (1, 7))]
JOBS.append(("sentence", (1, 1)))


def run(job):
    folder, data, method, (splits, checks), seed = job
    scores, questions = load_scores(folder / "scores.jsonl")[method], load_answers(data)
    rng = np.random.default_rng(seed)
    systems = len(questions[0].answers)
    total = np.zeros((RERUNS, systems))
    center, spread = np.zeros(systems), np.zeros(systems)
    for question in questions:
        for s, answer in enumerate(question.answers):
            p = np.array([row["support"] for row in scores[answer.id].values()])
            # Splits are drawn with replacement, so reruns are independent.
            for _ in range(splits):
                pick = p[rng.integers(len(p), size=RERUNS)]
                total[:, s] += rng.binomial(checks, pick).mean(1) / checks / splits
            score = p.mean(1)
            center[s] += score.mean()
            noise = (p * (1 - p)).sum(1).mean() / p.shape[1] ** 2
            spread[s] += (score.var() + noise / checks) / splits
    worst = 0.0
    for i, j in combinations(range(systems), 2):
        gap, sd = total[:, i] - total[:, j], (spread[i] + spread[j]) ** 0.5
        middle = center[i] - center[j]
        for step in STEPS:
            normal = (1 + erf(step / 2**0.5)) / 2
            worst = max(worst, abs(np.mean(gap < middle + step * sd) - normal))
    return f"{method}, {splits} splits x {checks} checks: largest error {worst:.4f}", worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = LOCAL / "datasets" / "claimvariance" / "ragtruth-plus-plus"
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--run", type=Path, default=LOCAL / "runs" / "claimvariance" / "main")
    args = parser.parse_args()
    jobs = [(args.run, args.data, m, d, [20261229, i]) for i, (m, d) in enumerate(JOBS)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        lines, worst = zip(*pool.map(run, jobs), strict=True)
    print("\n".join(lines))
    print(f"{'pass' if max(worst) <= LIMIT else 'FAIL'}: limit {LIMIT}, {RERUNS} reruns each")


if __name__ == "__main__":
    main()
