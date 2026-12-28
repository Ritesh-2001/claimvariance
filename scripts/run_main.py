"""Run the frozen main study. Safe to stop with Ctrl-C and start again."""

import argparse
from functools import partial
from pathlib import Path

from claimvariance.data import load_answers
from claimvariance.evaluator import Settings
from claimvariance.mlx_model import MLXModel
from claimvariance.protocol import verify, verify_data
from claimvariance.runner import run

LOCAL = Path.home() / "local-data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local snapshot folder")
    data = LOCAL / "datasets" / "claimvariance" / "ragtruth-plus-plus"
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--out", type=Path, default=LOCAL / "runs" / "claimvariance" / "main")
    args = parser.parse_args()
    lock = verify()
    verify_data(args.data)
    model = MLXModel(args.model)
    if model.name != lock["model"]:
        raise SystemExit(f"The study is frozen for {lock['model']}, not {model.name}")
    missing = run(
        model, load_answers(args.data), Settings(), args.out, partial(print, flush=True)
    )
    print(f"Finished. Missing scores: {missing}")


if __name__ == "__main__":
    main()
