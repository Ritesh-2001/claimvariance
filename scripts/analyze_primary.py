"""Compute the primary result from the finished main run. Uses no human labels."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from claimvariance.data import load_answers
from claimvariance.evaluator import Evaluator, panel
from claimvariance.primary import ANALYSES, MARGINS, analyze, stress_missing
from claimvariance.protocol import verify, verify_data
from claimvariance.store import RunStore

LOCAL = Path.home() / "local-data"


class SavedOnly:
    """Stands in for the model, so analysis can never make a new call."""

    def __init__(self, name: str):
        self.name = name

    def generate(self, *_, **__):
        raise SystemExit("The main run is not complete. Finish scripts/run_main.py first.")

    verdict = generate


def describe(label, result):
    sizes = ", ".join(f"{m} {result.size(m)}" for m in MARGINS)
    print(f"  {label}: {result.ratio:.3f} ({result.low:.3f} to {result.high:.3f})")
    print(f"    less noise: {result.direction}")
    print(f"    size of the difference by margin: {sizes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = LOCAL / "datasets" / "claimvariance" / "ragtruth-plus-plus"
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--run", type=Path, default=LOCAL / "runs" / "claimvariance" / "main")
    args = parser.parse_args()
    lock = verify()
    verify_data(args.data)
    calls = args.run / "calls.jsonl"
    if not calls.exists():
        raise SystemExit("There is no main run yet.")
    questions = load_answers(args.data)
    with RunStore(calls) as store:
        evaluator = Evaluator(SavedOnly(lock["model"]), store)
        for role, method, unit, budget in ANALYSES:
            data = panel(evaluator, questions, method, unit)
            result = analyze(*data, budget=budget)
            print(f"\n{role}: {method}, cost in {unit}, budget {budget}")
            if result.dropped:
                print(f"  PROVISIONAL: {result.dropped} questions are missing")
                describe("observed questions only", result)
                describe("allowing for missing", stress_missing(*data, budget=budget))
            else:
                describe("all questions", result)
            print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
