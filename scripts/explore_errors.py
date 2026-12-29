"""EXPLORATORY. Why does the evaluator disagree with people? Uses saved calls only.

Written after the labels were opened, so nothing here was planned. A sentence passes only
if all its claims pass, so several likely claims can multiply into a failure. This counts
how often that happens and what other rules would have done. Prints totals only.
"""

import argparse
from pathlib import Path

import numpy as np
from analyze_labels import LOCAL
from analyze_primary import SavedOnly

from claimvariance.agreement import balanced_accuracy, confusion, difference, estimate, ranking
from claimvariance.data import load_answers
from claimvariance.evaluator import Evaluator, _probability
from claimvariance.labels import load_spans, unsupported
from claimvariance.protocol import LABEL_FROZEN, LABEL_LOCK, ROOT, verify, verify_data
from claimvariance.sentences import split_sentences
from claimvariance.store import RunStore

RULES = {
    "all claims pass (the study rule)": np.prod,
    "weakest claim": np.min,
    "average claim": np.mean,
}


def show(x):
    return f"{x.value:.3f} ({x.low:.3f} to {x.high:.3f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = LOCAL / "datasets" / "claimvariance" / "ragtruth-plus-plus"
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--run", type=Path, default=LOCAL / "runs" / "claimvariance" / "main")
    args = parser.parse_args()
    lock = verify()
    verify(ROOT, LABEL_LOCK, LABEL_FROZEN)
    verify_data(args.data)
    questions = load_answers(args.data)
    spans = load_spans(args.data, questions)
    table = {rule: [] for rule in RULES}
    whole, bad, place, counts = [], [], [], []
    with RunStore(args.run / "calls.jsonl") as store:
        evaluator = Evaluator(SavedOnly(lock["model"]), store)
        heat, splits = evaluator.settings.temperature, evaluator.settings.splits
        for number, question in enumerate(questions):
            for answer in question.answers:
                sentences = split_sentences(answer.text)
                texts = [s.text for s in sentences]

                def chance(claim, question=question):
                    return _probability(evaluator._check(question, claim)["margin"], heat)

                rows = []
                for split in range(splits):
                    found = evaluator._split(question, answer, texts, "small", split)[0]
                    rows.append(
                        [
                            [chance(c) for c in ((found[i] if found else None) or [text])]
                            for i, text in enumerate(texts)
                        ]
                    )
                for i, text in enumerate(texts):
                    for rule, combine in RULES.items():
                        table[rule].append([combine(row[i]) for row in rows])
                    counts.append(np.mean([len(row[i]) for row in rows]))
                    whole.append([chance(text)])
                bad += unsupported(sentences, spans[answer.id])
                place += [number] * len(texts)
    table = {rule: np.array(rows) for rule, rows in table.items()}
    bad, place, counts, whole = (
        np.array(bad),
        np.array(place),
        np.array(counts),
        np.array(whole),
    )

    product, weakest = table["all claims pass (the study rule)"], table["weakest claim"]
    fails = product.mean(1) < 0.5
    alarms, misses = fails & ~bad, ~fails & bad
    print(f"{fails.sum()} sentences fail in most runs: {alarms.sum()} false alarms")
    print(f"{misses.sum()} sentences pass that people marked")
    for name, group in (("false alarms", alarms), ("correct failures", fails & bad)):
        only = ((product < 0.5) & (weakest >= 0.5)).mean(1)[group]
        print(
            f"  {name}: every claim more likely true than not in at least half the splits: "
            f"{(only >= 0.5).sum()} of {group.sum()} ({(only >= 0.5).mean():.0%})"
        )
    print("\nBy average number of claims in the sentence")
    for low, high in ((0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 99)):
        group = (counts >= low) & (counts < high)
        good, ill = group & ~bad, group & bad
        print(
            f"  {low} to {high}: {group.sum()} sentences, {bad[group].mean():.0%} marked, "
            f"good ones flagged {1 - product[good].mean():.0%} by claims and "
            f"{1 - whole[good].mean():.0%} whole, bad ones flagged "
            f"{1 - product[ill].mean():.0%} and {1 - whole[ill].mean():.0%}"
        )
    print("\nOther ways to combine the same claims")
    base = confusion(product, bad, place)
    sentence = confusion(whole, bad, place)
    for rule, support in (*table.items(), ("whole sentence", whole)):
        found = confusion(support, bad, place)
        print(
            f"  {rule}: flagged {1 - support.mean():.1%}, "
            f"balanced accuracy {show(estimate(balanced_accuracy, found))}, "
            f"ranking {show(ranking(support, bad, place))}"
        )
        if rule in RULES:
            print(
                f"    minus whole sentence {show(difference(balanced_accuracy, found, sentence))}"
            )
        if found is not base:
            print(
                f"    minus the study rule {show(difference(balanced_accuracy, found, base))}"
            )


if __name__ == "__main__":
    main()
