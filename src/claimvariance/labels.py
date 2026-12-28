"""Human labels. Do not import this module from inference code.

Scores by system stay sealed until the main run is complete.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .data import Question, read_rows
from .sentences import Sentence

REFUSAL = "Incorrect Refusal"


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str


def load_spans(folder: Path, questions: list[Question]) -> dict[str, list[Span]]:
    """Read spans.csv as answer ID to spans, checking each against the answer text."""
    texts = {a.id: a.text for q in questions for a in q.answers}
    columns = {"stable_id", "message_stable_id", "start_pos", "end_pos", "span_text", "label"}
    spans = defaultdict(list)
    for row in read_rows(Path(folder) / "spans.csv", columns):
        answer, start, end = (
            row["message_stable_id"],
            int(row["start_pos"]),
            int(row["end_pos"]),
        )
        if answer not in texts:
            raise ValueError(f"span {row['stable_id']} points to an unknown answer")
        if not 0 <= start < end <= len(texts[answer]):
            raise ValueError(f"span {row['stable_id']} is outside its answer")
        if texts[answer][start:end] != row["span_text"]:
            raise ValueError(f"span {row['stable_id']} does not match its answer text")
        spans[answer].append(Span(start, end, row["label"]))
    return {answer: sorted(spans[answer], key=lambda s: (s.start, s.end)) for answer in texts}


def unsupported(
    sentences: list[Sentence], spans: list[Span], *, include_refusals: bool = True
) -> list[bool]:
    """Whether each sentence shares at least one letter or digit with a marked span."""
    used = [s for s in spans if include_refusals or s.label != REFUSAL]

    def overlaps(sentence: Sentence, span: Span) -> bool:
        left = max(sentence.start, span.start) - sentence.start
        right = min(sentence.end, span.end) - sentence.start
        return left < right and any(c.isalnum() for c in sentence.text[left:right])

    return [any(overlaps(sentence, span) for span in used) for sentence in sentences]
