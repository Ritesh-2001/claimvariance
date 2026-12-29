"""Run the held-out budget test on the finished main run. Refuses to start until locked."""

import argparse
from pathlib import Path

import numpy as np
from analyze_labels import LOCAL, load_scores

from claimvariance.budget import (
    BUDGETS,
    DESIGNS,
    DIVISIONS,
    MAIN,
    POLICIES,
    PRICES,
    SECOND,
    divide,
    jackknife,
    judge,
    prepare,
    reading_saving,
)
from claimvariance.components import score_moments
from claimvariance.data import load_answers
from claimvariance.labels import load_spans, unsupported
from claimvariance.protocol import verify_data, verify_labels
from claimvariance.sentences import split_sentences

SEED = 20261229
# The first is the main one.
ANALYSES = (("small", "tokens"), ("small", "seconds"), ("self_contained", "tokens"))


def verdict(low, high):
    if high < 1:
        return "planner has less error"
    return "more questions has less error" if low > 1 else "unresolved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = LOCAL / "datasets" / "claimvariance" / "ragtruth-plus-plus"
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--run", type=Path, default=LOCAL / "runs" / "claimvariance" / "main")
    args = parser.parse_args()
    verify_labels(args.run)
    verify_data(args.data)
    questions = load_answers(args.data)
    scores = load_scores(args.run / "scores.jsonl")
    spans = load_spans(args.data, questions)
    human = [
        [1 - np.mean(unsupported(split_sentences(a.text), spans[a.id])) for a in q.answers]
        for q in questions
    ]
    task = [q.task for q in questions]
    halves = divide(task, DIVISIONS, np.random.default_rng(SEED))

    for number, (method, unit) in enumerate(ANALYSES):
        rows = [
            [[r for _, r in sorted(scores[method][a.id].items())] for a in q.answers]
            for q in questions
        ]
        mean, check = np.moveaxis(
            np.array([[[score_moments(r["support"]) for r in a] for a in q] for q in rows]),
            -1,
            0,
        )
        split_cost, check_cost = (
            np.array([[[r[f"{step}_{unit}"] for r in a] for a in q] for q in rows])
            for step in ("split", "check")
        )
        panel = prepare(mean, check, human, split_cost, check_cost, task)
        found, (ratio, gap) = judge(panel, halves), jackknife(panel, halves)
        print(f"\n{method}, cost in {unit}")
        k, m, saved = reading_saving(
            mean.var(2, ddof=1).mean(), check.mean(), split_cost.mean(), check_cost.mean()
        )
        print(f"  reading probabilities saves {saved:.0%} against {k} splits x {m} checks")
        for i, price in enumerate(PRICES):
            for j, budget in enumerate(BUDGETS):
                here = (0, i, j)
                role = {MAIN: "MAIN, ", SECOND: "SECOND, "}.get((price, budget), "")
                role = role if number == 0 else ""
                pick = found.chosen[i, j]
                splits, checks = DESIGNS[pick.argmax()]
                print(f"  {role}question price {price}, budget {budget}")
                print(
                    f"    planner: {found.questions[here]:.1f} questions, most often "
                    f"{splits} splits x {checks} checks ({pick.max():.0%} of halves)"
                )
                low, high = ratio[0][here], ratio[1][here]
                print(
                    f"    error over more questions {found.ratio[here]:.3f} "
                    f"({low:.3f} to {high:.3f}): {verdict(low, high)}"
                )
                print(
                    f"    error against people minus more questions "
                    f"{found.human[here] - found.human[1, i, j]:+.5f} "
                    f"({gap[0][here]:+.5f} to {gap[1][here]:+.5f})"
                )
                for p, name in enumerate(("planner", *POLICIES)):
                    print(
                        f"      {name}: {found.questions[p, i, j]:.1f} questions, error "
                        f"{found.evaluator[p, i, j]:.6f}, ratio {found.ratio[p, i, j]:.3f}, "
                        f"against people {found.human[p, i, j]:.6f}"
                    )


if __name__ == "__main__":
    main()
