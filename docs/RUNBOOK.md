# Offline runbook

Run from the repository root with uv and Python 3.12. The statistical checks need no model or benchmark. Stop on missing dependencies and review before changing the environment.

~~~sh
export UV_OFFLINE=1 HF_HUB_OFFLINE=1
uv lock --check
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python scripts/precision.py
uv run --locked python scripts/simulate_design.py
uv run --locked python scripts/simulate_primary.py
~~~

Expect a consistent lock, passing tests and clean style checks. The precision script prints 24 assumed scenarios. At SD 20 and n=68 the nominal half-width is 4.75 points. The simulation uses four worker processes, 400 trials per scenario and 500 bootstrap draws per trial. Its twelve rows compare estimates with an independent 20,000-question Monte Carlo approximation. Coverage can fall below 95%. The exact two-point distribution test in test_design.py provides a separate analytical check. The primary simulation runs 2,000 invented studies in each of 16 scenarios, and 20,000 in five of them, in about 20 seconds. Four rows are expected to say NO, for the reasons in the [methodology](METHODOLOGY.md#6-precision). None of these scripts measures model performance.

## Data provenance

The [upstream tree](https://huggingface.co/datasets/blue-guardrails/ragtruth-plus-plus/tree/afaec19e64122b4a58718dc31bcd555c97460233) identifies a reference revision. The original local download revision is unconfirmed. Preserve [local SHA-256 hashes](data.sha256) as the byte-level identity and reconcile upstream provenance before freeze. The local spans.csv corresponds to upstream hallucination_spans.csv. No redistribution rights are assumed.

~~~sh
manifest="$PWD/docs/data.sha256"
(cd "$HOME/local-data/datasets/claimvariance/ragtruth-plus-plus" && shasum -a 256 -c "$manifest")
~~~

Expect two OK lines. Stop on mismatch. Then run `uv run --locked python scripts/check_data.py`, which should report 68 questions, 408 answers and 865 human spans with none lost. Never fetch replacement files automatically. Keep raw inputs, prompts containing benchmark text, logs and model outputs under ~/local-data outside Git.

## Main run

The study is already frozen, so skip the freeze step unless a dated change in the [plan](PLAN.md) requires it again. The freeze records hashes, and later steps refuse to start if a frozen file, the data or the model changes.

~~~sh
export HF_HUB_OFFLINE=1
MODEL=<local snapshot folder>
uv run --no-sync python scripts/freeze.py --model $MODEL
caffeinate -i uv run --no-sync python scripts/run_main.py --model $MODEL
uv run --no-sync python scripts/analyze_primary.py
~~~

- **Before starting:** commit and push the lock, plug in the laptop and keep the lid open. The pilot peaked at 6 GB of memory. Expect about 13 hours.
- **Stopping:** Ctrl-C is safe. The same command continues from the saved calls.
- **Crashed calls** are tried twice, then recorded as missing. The last line shows how many scores are missing.
- **The analysis refuses to run** until every call it needs is saved. Do not open human labels before then.

## Rebuild the results

These need the dataset and the saved run, but no model. They take seconds. The first two should match the files in `experiments/results` exactly.

~~~sh
uv run --no-sync python scripts/analyze_labels.py
uv run --no-sync python scripts/analyze_budget.py
uv run --no-sync python scripts/explore_errors.py
uv run --no-sync python scripts/analyze_primary.py
uv run --no-sync --with matplotlib python scripts/figures.py
~~~

`scripts/make_review.py` writes a review page with dataset text beside the saved run. Never publish it.
