"""Run the pilot on original RAGTruth training prompts, never on study prompts.

Safe to stop and restart. Finished calls are saved outside Git and reused.
"""

import argparse
from functools import partial
from pathlib import Path

from claimvariance.data import load_answers, load_pilot
from claimvariance.evaluator import Settings
from claimvariance.mlx_model import MLXModel
from claimvariance.runner import run

LOCAL = Path.home() / "local-data"
SYSTEMS = ("gpt-3.5-turbo-0613", "llama-2-7b-chat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local snapshot folder")
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--data", type=Path, default=LOCAL / "datasets" / "claimvariance")
    parser.add_argument("--out", type=Path, required=True, help="use a new folder per pilot")
    args = parser.parse_args()
    study = load_answers(args.data / "ragtruth-plus-plus")
    questions = load_pilot(args.data / "ragtruth", study, args.per_task, SYSTEMS, 20261228)
    model = MLXModel(args.model)
    print(model.name, flush=True)
    run(model, questions, Settings(), args.out, partial(print, flush=True))


if __name__ == "__main__":
    main()
