# ClaimVariance

**When two systems score close together, should an evaluator split answers again, check the claims again, or test more questions?**

Many factuality evaluators split an answer into claims and check each one. Both steps can change between runs. ClaimVariance measures the noise from each, then asks which is worth repeating for the same cost. It uses six systems on 68 shared questions and reports noise beside agreement with human labels, because a stable score can still be wrong.

## Current status

Pre-inference. The package loads the data without its labels, cuts answers into sentences, splits and checks claims, and runs the primary analysis. Tests and simulations use invented data. The evaluator runs Qwen3.5-9B locally and passed its [pilot](docs/PILOT.md). There are no benchmark results.

## Start here

- [Research proposal](docs/PROPOSAL.md) and [literature review](docs/LITERATURE.md)
- [Methods and decision rules](docs/METHODOLOGY.md) and [draft inputs](experiments/configs/design.toml)
- [Work plan](docs/PLAN.md) and [runbook](docs/RUNBOOK.md)

With the existing Python 3.12 environment, run the offline checks below.

~~~sh
uv run --offline --locked pytest -q
uv run --offline --locked python scripts/simulate_primary.py
~~~

[RAGTruth++](https://huggingface.co/datasets/blue-guardrails/ragtruth-plus-plus) stays outside Git. No dataset or model is needed for these checks. Its dataset card states no licence.

## Licence

The code is available under the [MIT License](LICENSE). Datasets and model weights have their own terms.
