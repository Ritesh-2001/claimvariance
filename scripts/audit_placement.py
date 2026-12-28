"""Count pilot claims that look attached to the wrong sentence.

Rough rule: a claim is flagged when another sentence shares at least two more of its words
(four or more characters) than its own sentence does. Restatements are flagged too, so read
the flagged claims with --show before trusting a number. --show prints dataset text.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from claimvariance.data import load_answers, load_pilot
from claimvariance.prompts import parse_split
from claimvariance.sentences import split_sentences

LOCAL = Path.home() / "local-data"
SYSTEMS = ("gpt-3.5-turbo-0613", "llama-2-7b-chat")
OLD = re.compile(r"(?m)^\[(\d+)\]\s*(.+)$")  # reply format of the first pilot


def words(text):
    return set(re.findall(r"[a-z0-9]{4,}", text.lower()))


def claims(text, count):
    if OLD.search(text):
        found = ((int(m[1]) - 1, m[2]) for m in OLD.finditer(text))
        return [(i, claim) for i, claim in found if 0 <= i < count and "NONE" not in claim]
    parsed = parse_split(text, count) or []
    return [(i, claim) for i, group in enumerate(parsed) for claim in group or []]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="pilot run folders")
    parser.add_argument("--data", type=Path, default=LOCAL / "datasets" / "claimvariance")
    parser.add_argument("--show", action="store_true", help="print flagged claims")
    args = parser.parse_args()
    study = load_answers(args.data / "ragtruth-plus-plus")
    questions = load_pilot(args.data / "ragtruth", study, 5, SYSTEMS, 20261228)
    answers = {
        a.id: [s.text for s in split_sentences(a.text)] for q in questions for a in q.answers
    }
    for run in args.runs:
        flagged, total, seen = Counter(), 0, set()
        for line in (run / "calls.jsonl").read_bytes().splitlines():
            call = json.loads(line)
            if call["kind"] != "split" or call["attempt"] or "text" not in call:
                continue
            sentences = answers[call["answer"]]
            for index, claim in claims(call["text"], len(sentences)):
                shared = [len(words(claim) & words(s)) for s in sentences]
                total += 1
                if max(shared) >= shared[index] + 2:
                    flagged[call["answer"]] += 1
                    seen.add((sentences[index], claim, sentences[shared.index(max(shared))]))
        count = flagged.total()
        print(
            f"{run.name}: {count} of {total} claims flagged ({count / total:.1%}), "
            f"in {len(flagged)} of {len(answers)} answers, {len(seen)} different claims"
        )
        if args.show:
            for own, claim, other in sorted(seen):
                print(f"\n  claim: {claim}\n  under: {own}\n  closer to: {other}")


if __name__ == "__main__":
    main()
