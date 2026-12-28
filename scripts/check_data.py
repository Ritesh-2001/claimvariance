"""Check the local RAGTruth++ copy. Prints structure only, never labels by system."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from claimvariance.data import duplicate_groups, load_answers
from claimvariance.labels import load_spans, unsupported
from claimvariance.sentences import split_sentences

HASHES = Path(__file__).parents[1] / "docs" / "data.sha256"
DEFAULT = Path.home() / "local-data" / "datasets" / "claimvariance" / "ragtruth-plus-plus"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT)
    folder = parser.parse_args().data
    for line in HASHES.read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the recorded copy")
    print("Files match the recorded hashes")

    questions = load_answers(folder)
    answers = [a for q in questions for a in q.answers]
    print(f"Questions: {len(questions)} {dict(Counter(q.task for q in questions))}")
    print(f"Answers: {len(answers)}, systems: {len(questions[0].answers)}")
    groups = duplicate_groups([q.evidence for q in questions])
    print(f"Near-duplicate evidence: {len(groups) - len(set(groups))}")

    sentences = {a.id: split_sentences(a.text) for a in answers}
    counts = sorted(len(s) for s in sentences.values())
    words = sorted(len(s.text.split()) for group in sentences.values() for s in group)
    if counts[0] == 0:
        raise SystemExit("an answer has no sentences")
    for name, values in (("Sentences per answer", counts), ("Words per sentence", words)):
        middle, high = values[len(values) // 2], values[int(len(values) * 0.95)]
        print(f"{name}: median {middle}, 95th percentile {high}, maximum {values[-1]}")
    print(f"Sentences: {sum(counts)}")

    spans = load_spans(folder, questions)
    lost = sum(
        not any(unsupported(sentences[key], [span]))
        for key, group in spans.items()
        for span in group
    )
    print(f"Human spans: {sum(map(len, spans.values()))}, touching no sentence: {lost}")


if __name__ == "__main__":
    main()
