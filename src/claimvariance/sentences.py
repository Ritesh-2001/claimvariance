"""Cut answers into sentences with fixed rules, so this step never adds noise."""

import re
from dataclasses import dataclass

# Closing quotes, brackets, Markdown marks and a source citation may follow the punctuation.
_BREAK = re.compile(
    r"[.!?]+[\"'”’)\]*_]*(?:\s*\((?:[Pp]assages?|[Ss]ources?)\b[^()]*\))?"
    r"(?:\s+(?=[\"'“‘(\[*_]*(?P<next>[^\W_]))|$)"
)
_LIST_MARKER = re.compile(r"[*_]*\(?(\d{1,3}|[A-Za-z])[.)][*_]*")
_INITIALS = re.compile(r"(?:^|[\s(\"'“‘])(?:[A-Z]\.)+$")
_ABBREVIATION = re.compile(
    r"(?:^|[\s(\"'“‘])(?:Mr|Mrs|Ms|Dr|Prof|St|Mt|Ft|Gen|Sen|Rep|Gov|Lt|Col|Sgt|Capt|Cpl|Maj|"
    r"Rev|Hon|No|Nos|Fig|vs|e\.g|i\.e|cf|approx|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$"
)


@dataclass(frozen=True)
class Sentence:
    """Position in the original answer. text always equals answer[start:end]."""

    start: int
    end: int
    text: str


def split_sentences(answer: str) -> list[Sentence]:
    """Split at line breaks and at sentence-ending punctuation.

    List markers stay with their item, and citations such as (Passage 2) with the sentence
    before them. Titles, initials and common abbreviations do not end
    a sentence. Pieces with no letters or digits, such as a rule of dashes, are skipped.
    """
    found = []
    for line in re.finditer(r"[^\r\n]+", answer):
        cuts, text = [0], line.group()
        for match in _BREAK.finditer(text):
            if match["next"] and match["next"].islower():
                continue
            before = text[cuts[-1] : match.end()].strip()
            if _LIST_MARKER.fullmatch(before):
                continue
            if _INITIALS.search(before) or _ABBREVIATION.search(before):
                continue
            cuts.append(match.end())
        for start, end in zip(cuts, [*cuts[1:], len(text)], strict=True):
            piece = text[start:end]
            if any(c.isalnum() for c in piece):
                left = line.start() + start + len(piece) - len(piece.lstrip())
                right = line.start() + start + len(piece.rstrip())
                found.append(Sentence(left, right, answer[left:right]))
    return found
