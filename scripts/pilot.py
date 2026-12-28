"""Run the pilot on original RAGTruth training prompts, never on study prompts.

Safe to stop and restart. Finished calls are saved outside Git and reused.
"""

import argparse
import json
import time
from pathlib import Path

from claimvariance.data import load_answers, load_pilot
from claimvariance.evaluator import Evaluator, Settings
from claimvariance.mlx_model import MLXModel
from claimvariance.prompts import METHODS
from claimvariance.store import RunStore

LOCAL = Path.home() / "local-data"
SYSTEMS = ("gpt-3.5-turbo-0613", "llama-2-7b-chat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local snapshot folder")
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--splits", type=int, default=6)
    parser.add_argument("--data", type=Path, default=LOCAL / "datasets" / "claimvariance")
    parser.add_argument("--out", type=Path, default=LOCAL / "runs" / "claimvariance" / "pilot")
    args = parser.parse_args()

    study = load_answers(args.data / "ragtruth-plus-plus")
    questions = load_pilot(args.data / "ragtruth", study, args.per_task, SYSTEMS, 20261228)
    model = MLXModel(args.model)
    print(model.name, flush=True)
    start = time.perf_counter()
    with (
        RunStore(args.out / "calls.jsonl") as store,
        open(args.out / "scores.jsonl", "w", encoding="utf-8") as scores,
    ):
        evaluator = Evaluator(model, store, Settings(splits=args.splits))
        for number, question in enumerate(questions, 1):
            for answer in question.answers:
                for method in METHODS:
                    for split in range(1 if method == "sentence" else args.splits):
                        result = evaluator.score(question, answer, method, split)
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
            peak = model.mx.get_peak_memory() / 1e9
            print(
                f"{number}/{len(questions)} questions, {len(store)} calls, "
                f"{minutes:.1f} min, peak {peak:.1f} GB",
                flush=True,
            )


if __name__ == "__main__":
    main()
