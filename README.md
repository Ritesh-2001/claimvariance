# ClaimVariance

**When two systems score close together, should an evaluator split answers again, check the claims again, or test more questions?**

Many factuality evaluators split an answer into claims and check each one. Both steps can change between runs. ClaimVariance measures the noise from each, then asks which is worth repeating for the same cost. It uses six systems on 68 shared questions and reports noise beside agreement with human labels, because a stable score can still be wrong.

## Current status

Three analyses are complete, each locked before its results were seen. See the [results](docs/RESULTS.md).

1. **Re-split or re-check?** It depends on cost. Splitting again left 10% less rerun variance than checking again at equal token cost (ratio 0.90, 95% interval 0.86 to 0.94). At equal measured time on a laptop, checking again won (1.51, 1.34 to 1.71).
2. **Does it match people?** Moderately. Small claims beat whole sentences on balanced accuracy, 0.69 against 0.65 (gain 0.038, 0.019 to 0.057), though some of that may come from being stricter. Consistent error made up 76% of the error in system gaps, so repeats of either kind fix only a small part.
3. **More questions or more repeats?** When a new question costs five passes, fewer questions with repeats had 14% to 23% less error on held-out questions. Counting tokens, more questions come first when they are cheap.

![Most of the error in comparing systems is consistent](docs/figures/errors.png)

One model, one benchmark and one laptop.

The package loads the data without its labels, cuts answers into sentences, splits and checks claims, and runs the primary analysis. Tests and simulations use invented data. The evaluator runs Qwen3.5-9B locally and passed its [pilot](docs/PILOT.md). The [design was frozen](docs/protocol.lock.json) before the main run.

## Start here

- [Research proposal](docs/PROPOSAL.md) and [literature review](docs/LITERATURE.md)
- [Methods and decision rules](docs/METHODOLOGY.md) and [settings](experiments/configs/design.toml)
- **[Report](docs/REPORT.md)**
- [Results](docs/RESULTS.md), with the locked plans for the [comparison with human labels](docs/LABELS.md) and [budget test](docs/BUDGET.md)
- [Amendments and failed checks](docs/AMENDMENTS.md)
- [Work plan](docs/PLAN.md) and [runbook](docs/RUNBOOK.md)

With the existing Python 3.12 environment, run the offline checks below.

~~~sh
uv run --offline --locked pytest -q
uv run --offline --locked python scripts/simulate_primary.py
~~~

[RAGTruth++](https://huggingface.co/datasets/blue-guardrails/ragtruth-plus-plus) stays outside Git. No dataset or model is needed for these checks. Its dataset card states no licence.

## Licence

The code is available under the [MIT License](LICENSE). Datasets and model weights have their own terms.
