"""Compare the finished main run with human labels. Refuses to start until locked."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from claimvariance.agreement import (
    METRICS,
    balanced_accuracy,
    confusion,
    difference,
    estimate,
    ranking,
    system_gaps,
)
from claimvariance.components import score_moments
from claimvariance.data import load_answers
from claimvariance.labels import load_spans, unsupported
from claimvariance.prompts import METHODS
from claimvariance.protocol import verify_data, verify_labels
from claimvariance.sentences import split_sentences

LOCAL = Path.home() / "local-data"
# The first comparison is the main one.
COMPARISONS = (
    ("small", "sentence"),
    ("self_contained", "sentence"),
    ("small", "self_contained"),
)


def load_scores(path: Path) -> dict:
    """Saved rows as method, answer and split."""
    rows = defaultdict(lambda: defaultdict(dict))
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row["support"] is None:
            raise SystemExit("A score is missing. Decide how to treat it before using labels.")
        rows[row["method"]][row["answer"]][row["split"]] = row
    return rows


def show(x, digits=3):
    return f"{x.value:.{digits}f} ({x.low:.{digits}f} to {x.high:.{digits}f})"


def report(questions, scores, spans, include_refusals, only=lambda q: True):
    """Print sentence agreement and return the counts and human scores by answer."""
    support, bad, place, human = {m: [] for m in METHODS}, [], [], {}
    kept = [q for q in questions if only(q)]
    for number, question in enumerate(kept):
        for answer in question.answers:
            sentences = split_sentences(answer.text)
            marks = unsupported(sentences, spans[answer.id], include_refusals=include_refusals)
            human[answer.id] = 1 - float(np.mean(marks))
            bad += marks
            place += [number] * len(marks)
            for method in METHODS:
                saved = scores[method][answer.id]
                table = np.array([saved[k]["support"] for k in sorted(saved)]).T
                if len(table) != len(marks):
                    raise SystemExit(f"answer {answer.id} has a different sentence count")
                support[method].append(table)
    bad, place = np.array(bad), np.array(place)
    print(f"  {len(bad)} sentences, {bad.mean():.1%} marked unsupported by people")
    counts = {}
    for method in METHODS:
        table = np.concatenate(support[method])
        counts[method] = confusion(table, bad, place)
        print(f"  {method}: {1 - table.mean():.1%} flagged")
        for name, metric in METRICS.items():
            print(f"    {name} {show(estimate(metric, counts[method]))}")
        print(f"    ranking {show(ranking(table, bad, place))}")
    for first, second in COMPARISONS:
        gap = difference(balanced_accuracy, counts[first], counts[second])
        if gap.excludes_zero:
            verdict = f"{first if gap.value > 0 else second} agrees better"
        else:
            verdict = "unresolved"
        role = "MAIN: " if (first, second) == COMPARISONS[0] else ""
        print(f"  {role}{first} minus {second}, balanced accuracy {show(gap)}: {verdict}")
    return human


def gaps(questions, scores, human, method):
    systems = [a.system for a in questions[0].answers]
    rows = [[scores[method][a.id] for a in q.answers] for q in questions]
    moments = np.array(
        [[[score_moments(r[k]["support"]) for k in sorted(r)] for r in line] for line in rows]
    )
    flat = [r for line in rows for answer in line for r in answer.values()]
    prices = {
        unit: sum(r[f"split_{unit}"] for r in flat) / sum(r[f"check_{unit}"] for r in flat)
        for unit in ("tokens", "seconds")
    }
    truth = np.array([[human[a.id] for a in q.answers] for q in questions])
    pairs = system_gaps(moments[..., 0], moments[..., 1], truth, prices)
    clear = [p for p in pairs if p.human.excludes_zero]
    ties = sum(p.human.value == 0 for p in pairs)
    print(f"\n{method}: {len(pairs)} system pairs, {len(clear)} clear to people, {ties} tied")
    print(f"  average score minus human score {(moments[..., 0].mean(2) - truth).mean():+.3f}")
    bias = np.mean([p.bias_squared for p in pairs])
    for design in pairs[0].rerun:
        noise = np.mean([p.rerun[design] for p in pairs])
        wrong = [[p.wrong_winner(design) for p in g if p.human.value] for g in (pairs, clear)]
        print(
            f"  {design}: squared error {bias + noise:.6f} = bias {bias:.6f} + rerun noise "
            f"{noise:.6f}, wrong winners expected {sum(wrong[0]):.2f} of {len(wrong[0])}, "
            f"among clear pairs {sum(wrong[1]):.2f} of {len(wrong[1])}"
        )
    for p in pairs:
        print(
            f"    {systems[p.first]} minus {systems[p.second]}: people {show(p.human)}, "
            f"evaluator {p.evaluator:.3f}, error {show(p.error)}"
        )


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

    print("ALL LABELS")
    human = report(questions, scores, spans, True)
    for method in METHODS:
        gaps(questions, scores, human, method)
    print("\nWITHOUT INCORRECT REFUSALS")
    human = report(questions, scores, spans, False)
    for method in METHODS:
        gaps(questions, scores, human, method)
    for task in sorted(Counter(q.task for q in questions)):
        print(f"\nEXPLORATORY, {task} only")
        report(questions, scores, spans, True, lambda q, task=task: q.task == task)


if __name__ == "__main__":
    main()
