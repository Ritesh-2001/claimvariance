"""Write the hand-review page: 50 random disagreements and 50 other random sentences.

The page holds dataset text, so it is saved outside Git. Do not publish it. Each item is
judged first and only then shows the human marks and the evaluator's reasoning. Answers stay
in the browser until exported. Everything comes from saved calls, so no model runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from analyze_labels import LOCAL, load_scores
from analyze_primary import SavedOnly

from claimvariance.data import load_answers, read_rows
from claimvariance.evaluator import Evaluator, _probability
from claimvariance.labels import load_spans, unsupported
from claimvariance.protocol import LABEL_FROZEN, LABEL_LOCK, ROOT, verify, verify_data
from claimvariance.sentences import split_sentences
from claimvariance.store import RunStore

SEED, EACH, METHOD, SPLIT = 20261229, 50, "small", 0
JUDGEMENTS = ("Supported", "Not supported", "Makes no claim", "Cannot tell")
CAUSES = (
    "Evaluator right, human mark wrong or missing",
    "Checker misread the evidence",
    "Checker too strict about wording",
    "Splitter changed or invented a claim",
    "Splitter lost context, such as who or when",
    "Only part of the sentence is wrong",
    "Refusal, opinion or general advice",
    "Genuinely unclear",
    "No disagreement",
)
PAGE = Path(__file__).with_name("review.html")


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
    scores = load_scores(args.run / "scores.jsonl")[METHOD]
    spans = load_spans(args.data, questions)
    columns = {"stable_id", "message_stable_id", "start_pos", "end_pos", "label", "reasoning"}
    reasons = {}
    for row in read_rows(args.data / "spans.csv", columns):
        place = row["message_stable_id"], int(row["start_pos"]), int(row["end_pos"])
        reasons[place] = row["reasoning"]

    pool = []
    for question in questions:
        for answer in question.answers:
            sentences = split_sentences(answer.text)
            bad = unsupported(sentences, spans[answer.id])
            rows = scores[answer.id].values()
            support = np.mean([row["support"] for row in rows], axis=0)
            for i, sentence in enumerate(sentences):
                pool.append((question, answer, i, sentence, bad[i], float(support[i])))
    # A disagreement is a sentence that most runs of the evaluator judge unlike people.
    clash = [n for n, item in enumerate(pool) if item[4] == (item[5] >= 0.5)]
    rng = np.random.default_rng(SEED)
    first = rng.choice(clash, EACH, replace=False).tolist()
    rest = sorted(set(range(len(pool))) - set(first))
    second = rng.choice(rest, EACH, replace=False).tolist()
    order = rng.permutation(first + second).tolist()

    items = []
    with RunStore(args.run / "calls.jsonl") as store:
        evaluator = Evaluator(SavedOnly(lock["model"]), store)
        heat = evaluator.settings.temperature
        for n in order:
            question, answer, i, sentence, bad, support = pool[n]
            texts = [s.text for s in split_sentences(answer.text)]
            found = evaluator._split(question, answer, texts, METHOD, SPLIT)[0]
            claims = (found[i] if found else None) or [sentence.text]
            checks = [
                (c, round(_probability(evaluator._check(question, c)["margin"], heat), 3))
                for c in claims
            ]
            marks = [
                {
                    "text": answer.text[s.start : s.end],
                    "label": s.label,
                    "reason": reasons[answer.id, s.start, s.end],
                }
                for s in spans[answer.id]
                if s.start < sentence.end and sentence.start < s.end
            ]
            items.append(
                {
                    "id": f"{answer.id}#{i}",
                    "group": "disagreement" if n in first else "random",
                    "question": question.question or "Summarize the text.",
                    "evidence": question.evidence,
                    "before": answer.text[: sentence.start],
                    "sentence": sentence.text,
                    "after": answer.text[sentence.end :],
                    "bad": bad,
                    "support": round(support, 3),
                    "claims": checks,
                    "marks": marks,
                }
            )
    # Escaping "<" keeps dataset text from closing the script tag. The page only ever
    # inserts it as plain text.
    payload = json.dumps(
        {"items": items, "judgements": JUDGEMENTS, "causes": CAUSES}, ensure_ascii=True
    ).replace("<", "\\u003c")
    out = args.run / "review.html"
    out.write_text(PAGE.read_text().replace("__DATA__", payload), encoding="utf-8")
    print(f"{len(clash)} of {len(pool)} sentences disagree. Wrote {len(items)} items to {out}")


if __name__ == "__main__":
    main()
