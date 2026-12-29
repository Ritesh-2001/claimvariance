# ClaimVariance: Where Should an LLM Evaluator Spend Its Next Call?

**Research proposal.** The [pilot](PILOT.md) and the [primary result](RESULTS.md) are done.

## Why this matters

Many factuality evaluators split an answer into claims and check each one. Both steps can change between runs. One run may split "The store opened in 2019 and closed in 2022" into two claims, while another leaves it whole. The checker may also judge the same claim differently.

When two systems score close together, you can spend more calls on splitting again or on checking again. Most reports do not say which would help. Neither fixes an evaluator that is consistently wrong, so we also compare its scores with human labels.

## Primary question

**Once every benchmark question has been used, does spending the same extra budget on re-splitting or on re-checking reduce noise more?**

We compare two ways to spend twice the cost of one full pass on 68 questions, using small claims:

- **Re-split:** split each answer twice and check each set of claims once.
- **Re-check:** split each answer once and spend the rest on repeated checks.

The result is the ratio of their noise, with a 95% interval. Below 1 favours re-splitting, above 1 favours re-checking, and an interval that includes 1 leaves the direction unresolved. We report separately whether the difference is large enough to matter. The answer depends on how noisy and how costly each step is, so it cannot be known before measuring.

## Secondary questions

1. **Sources of noise.** What share of rerun noise comes from splitting? We report an estimate and interval, with no pass mark.
2. **Claim size.** How do small claims, self-contained claims and whole sentences compare on noise, missed content and agreement with humans?
3. **More questions or more repeats?** At what price per new question do repeats start to pay?
4. **Reading probabilities.** How much is saved when the evaluator can read the checker's verdict probability instead of paying for repeated verdicts? Theory already says this cannot add noise, so only the size of the saving is of interest.

Prompt wording, temperature and a second checker are exploratory.

## What would change our minds

| Expectation | Evidence against it |
| --- | --- |
| Re-splitting reduces noise more than re-checking at equal cost | The interval for the noise ratio lies above 1 |
| More questions beat repeats while questions are cheap | A design with repeats has less error at the same cost |
| The least noisy claim size is not the most accurate | One claim size is best on both |

## Why every outcome is useful

- **Re-splitting wins:** tools that fix one set of claims and repeat only the checks spend their budget poorly.
- **Re-checking wins:** claims can be saved and reused, and effort belongs in the checker.
- **Similar:** the choice matters little for this evaluator.
- **Unresolved:** 68 questions are too few to tell, and the noise estimates show how many would be needed.
- **Human disagreement is much larger than the noise:** repeats are the wrong fix, and the evaluator itself needs work.

## What may be new

Nested noise estimates, budget planning and comparisons of splitting methods all exist already. What we did not find is a study that holds the answers and evidence fixed, repeats splitting and checking separately, and compares their value at equal cost. This stays a provisional claim until the [remaining literature checks](LITERATURE.md#still-to-check) are done.

## Outputs and scope

A reproducible local study, a small tested Python library and a short report, including null or unresolved results. Version 1 has one model family, one dataset and fixed evidence. It leaves out adaptive algorithms, web search and a command-line tool.

See the [methodology](METHODOLOGY.md), [literature review](LITERATURE.md) and [work plan](PLAN.md).
