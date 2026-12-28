"""Score a set of questions and save one row per answer, method and split."""

import json
import time
from collections.abc import Callable
from pathlib import Path

from .data import Question
from .evaluator import Evaluator, Model, Settings
from .prompts import METHODS
from .store import RunStore


def run(
    model: Model,
    questions: list[Question],
    settings: Settings,
    folder: Path,
    report: Callable[[str], None] = print,
) -> int:
    """Return how many scores are missing. Finished calls are reused after a restart.

    Rows name the answer but not the system that wrote it.
    """
    start, missing = time.perf_counter(), 0
    folder = Path(folder)
    with (
        RunStore(folder / "calls.jsonl") as store,
        open(folder / "scores.jsonl", "w", encoding="utf-8") as scores,
    ):
        evaluator = Evaluator(model, store, settings)
        for number, question in enumerate(questions, 1):
            for answer in question.answers:
                for method in METHODS:
                    for split in range(1 if method == "sentence" else settings.splits):
                        result = evaluator.score(question, answer, method, split)
                        missing += result.support is None
                        row = {
                            "question": question.id,
                            "task": question.task,
                            "answer": answer.id,
                            "method": method,
                            "split": split,
                            **vars(result),
                        }
                        scores.write(json.dumps(row) + "\n")
            scores.flush()
            minutes = (time.perf_counter() - start) / 60
            report(
                f"{number}/{len(questions)} questions, {len(store)} calls saved, "
                f"{missing} scores missing, {minutes:.1f} min"
            )
    return missing
