"""Load RAGTruth++ answers without human labels. Labels live in labels.py on purpose."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_QA = re.compile(
    r"Briefly answer the following question:\n(?P<question>.+?)\n"
    r"Bear in mind that your response should be strictly based on the following \w+ passages:\n"
    r"(?P<evidence>.+?)\n?"
    r"In case the passages do not contain the necessary information to answer the question, "
    r'please reply with: "Unable to answer based on given passages\."\noutput:',
    re.DOTALL,
)
_SUMMARY = re.compile(
    r"Summarize the following news within \d+ words:\n(?P<evidence>.+?)\n*output:", re.DOTALL
)


@dataclass(frozen=True)
class Answer:
    id: str
    system: str
    text: str


@dataclass(frozen=True)
class Question:
    """One prompt and every system's answer to it, ordered by system name."""

    id: str
    task: str
    question: str | None
    evidence: str
    answers: tuple[Answer, ...]


def read_rows(path: Path, columns: set[str]) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = columns - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} lacks columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    ids = [row["stable_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} has duplicate IDs")
    return rows


def parse_prompt(prompt: str) -> tuple[str, str | None, str]:
    """Return task, question and evidence. Unknown prompt formats are an error."""
    if match := _QA.fullmatch(prompt):
        return "qa", match["question"].strip(), match["evidence"].strip()
    if match := _SUMMARY.fullmatch(prompt):
        return "summary", None, match["evidence"].strip()
    raise ValueError("prompt matches neither known template")


def load_answers(folder: Path) -> list[Question]:
    """Read messages.csv and check that every question has the same systems.

    The upstream quality flag is dropped because it reflects a human judgement.
    """
    columns = {"stable_id", "message_thread_stable_id", "role", "text", "meta"}
    threads = defaultdict(list)
    for row in read_rows(Path(folder) / "messages.csv", columns):
        threads[row["message_thread_stable_id"]].append(row)

    by_prompt = defaultdict(list)
    for thread, rows in threads.items():
        roles = {row["role"]: row for row in rows}
        if len(rows) != 2 or set(roles) != {"user", "assistant"}:
            raise ValueError(f"thread {thread} is not one prompt and one answer")
        reply = roles["assistant"]
        if not reply["text"].strip():
            raise ValueError(f"answer {reply['stable_id']} is empty")
        system = json.loads(reply["meta"])["model"]
        by_prompt[roles["user"]["text"]].append(
            Answer(reply["stable_id"], system, reply["text"])
        )

    questions = []
    for prompt, answers in by_prompt.items():
        task, question, evidence = parse_prompt(prompt)
        key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
        ordered = tuple(sorted(answers, key=lambda a: a.system))
        questions.append(Question(key, task, question, evidence, ordered))
    if not questions:
        raise ValueError("no questions found")
    systems = {tuple(a.system for a in q.answers) for q in questions}
    if len(systems) != 1 or len(set(next(iter(systems)))) != len(next(iter(systems))):
        raise ValueError("every question needs exactly one answer from each system")
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("question IDs collide")
    return sorted(questions, key=lambda q: q.id)


def load_pilot(
    folder: Path, study: list[Question], per_task: int, systems: tuple[str, ...], seed: int
) -> list[Question]:
    """Pick original RAGTruth training prompts that do not overlap with the study.

    Only the text is read. The labels in response.jsonl are ignored.
    """
    folder = Path(folder)
    with open(folder / "source_info.jsonl", encoding="utf-8") as file:
        sources = {row["source_id"]: row["prompt"] for row in map(json.loads, file)}
    answers = defaultdict(dict)
    with open(folder / "response.jsonl", encoding="utf-8") as file:
        for row in map(json.loads, file):
            if row["split"] == "train" and row["model"] in systems and row["response"].strip():
                answer = Answer(f"pilot-{row['id']}", row["model"], row["response"])
                answers[row["source_id"]][row["model"]] = answer
    order = sorted(answers, key=lambda s: hashlib.sha256(f"{seed}|{s}".encode()).digest())
    chosen: list[Question] = []
    counts = {"qa": 0, "summary": 0}
    for source in order:
        if set(answers[source]) != set(systems):
            continue
        try:
            task, question, evidence = parse_prompt(sources[source])
        except ValueError:
            continue  # data-to-text prompts are not part of the study
        if counts[task] >= per_task:
            continue
        others = [q.evidence for q in (*study, *chosen)]
        if duplicate_groups([evidence, *others], 0.2).count(0) > 1:
            continue
        counts[task] += 1
        ordered = tuple(answers[source][s] for s in sorted(systems))
        chosen.append(Question(f"pilot-{source}", task, question, evidence, ordered))
        if all(n == per_task for n in counts.values()):
            return chosen
    raise ValueError("not enough separate training prompts")


def duplicate_groups(texts: list[str], threshold: float = 0.5) -> list[int]:
    """Give near-duplicate texts the same number, for grouped resampling.

    Two texts match when the overlap of their five-word sequences reaches the threshold.
    Matches chain together, so A and C share a group if both match B.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be above 0 and at most 1")
    shingles = []
    for text in texts:
        words = re.findall(r"\w+", text.lower())
        width = min(5, len(words))
        shingles.append(
            {tuple(words[i : i + width]) for i in range(len(words) - width + 1)}
            if words
            else set()
        )
    group = list(range(len(texts)))
    for i, a in enumerate(shingles):
        for j, b in enumerate(shingles[:i]):
            if a and b and len(a & b) >= threshold * len(a | b) and group[i] != group[j]:
                old, new = max(group[i], group[j]), min(group[i], group[j])
                group = [new if g == old else g for g in group]
    return group
