# Results

Three analyses, each locked before its results were seen: the [primary result](#primary-result), the [comparison with human labels](#comparison-with-human-labels) and the [budget test](#budget-test). Full output is in [experiments/results](../experiments/results).

## Primary result

**29 December 2026.** Qwen3.5-9B on all 68 RAGTruth++ questions and 408 answers, under the [frozen protocol](protocol.lock.json). No human label had been opened when this was written.

**Counting tokens, splitting again reduced noise more than checking again. Counting measured time on this laptop, checking again won.**

| Analysis | Noise ratio (95% interval) | Less noise | Difference at the 10% margin |
| --- | --- | --- | --- |
| **Primary: small claims, tokens, two passes** | **0.897 (0.856 to 0.941)** | **Re-split** | Unresolved |
| Small claims, measured seconds, two passes | 1.510 (1.337 to 1.705) | Re-check | Meaningful |
| Small claims, tokens, three passes | 0.778 (0.719 to 0.843) | Re-split | Meaningful |
| Self-contained claims, tokens, two passes | 0.912 (0.882 to 0.943) | Re-split | Unresolved |

![Noise ratio against the cost of a split](figures/cost.png)

The ratio is re-split variance over re-check variance at equal expected cost. Below 1 favours re-splitting. For the primary result, size is meaningful at a 5% margin and similar at a 15% margin. The three other rows are secondary and are not adjusted for multiple comparisons.

### What it means

- **Checking is the noisier step.** Splitting caused 23% (18% to 28%) of rerun noise with small claims, and 22% (19% to 25%) with self-contained claims.
- **Re-splitting can still win,** because a new split also gets fresh checks, and in tokens a split costs only 0.43 of a checking pass.
- **The primary gain is modest.** A ratio of 0.897 is about 5% less standard error, with a range of 3% to 7%. We cannot say whether it passes our 10% margin.
- **Cost decides the winner.** With these noise levels and two passes, re-splitting wins while a split costs less than about 0.88 of a checking pass. In measured time a split cost 5.4 checking passes, because splitting writes text and a check writes one token. The 0.88 is a point estimate worked out after the run.

### Run quality

| Check | Result |
| --- | --- |
| Questions and scores missing | 0 of 68, and 0 of 5,304 |
| Crashed calls | 0 of 34,503 |
| Splits needing a second try | 4 of 4,896 |
| Lowest probability on Yes and No together | 0.995 |
| Sentences that gave no claims or were skipped, small claims | 4.2% |
| Model time | 10.3 hours |

Separate code, sharing nothing with the library, recalculated all four rows from the saved scores and matched to three decimals. The time cost ratio was 5.3 in the first half of the run and 5.5 in the second. The laptop ran partly on battery.

### Limits

- This is about noise, not accuracy. It does not show that either option agrees better with people. See the next section.
- One model, one temperature, one benchmark and one laptop. The time result depends on the hardware and software.
- In simulation the interval covered the truth about 94% of the time. Its errors leaned towards re-checking, not towards the primary finding.

SHA-256 of the saved run, kept outside Git: `calls.jsonl` c116a365463432d66b342594a4442d09588ba2bb4a42fa241a1703e1ec79199b, `scores.jsonl` 4b59ac76f3189745ca15bdcfde7ee8fe673bc6c19694698f0ba4aaa8f662019f.

## Comparison with human labels

**29 December 2026,** after the [second lock](labels.lock.json) was public. Method: [LABELS.md](LABELS.md). People marked 28.3% of the 2,305 sentences as unsupported.

**Small claims match people better than whole sentences at finding unsupported sentences.** The gain in balanced accuracy is 0.038 (0.019 to 0.057). Agreement is moderate for every method.

| Measure, one run | Small claims | Self-contained | Whole sentences |
| --- | --- | --- | --- |
| **Balanced accuracy** (chance is 0.5) | **0.687** (0.663 to 0.711) | 0.682 (0.656 to 0.708) | 0.649 (0.620 to 0.678) |
| Precision | 0.494 (0.430 to 0.557) | 0.504 (0.435 to 0.573) | 0.531 (0.448 to 0.614) |
| Recall | 0.628 (0.586 to 0.671) | 0.595 (0.548 to 0.641) | 0.457 (0.399 to 0.515) |
| F1 | 0.553 (0.509 to 0.597) | 0.546 (0.499 to 0.592) | 0.491 (0.439 to 0.544) |
| Ranking, ignores strictness | 0.788 (0.755 to 0.821) | 0.785 (0.751 to 0.819) | 0.770 (0.730 to 0.809) |

![Agreement with people by method](figures/agreement.png)

Self-contained claims also beat whole sentences, by 0.033 (0.017 to 0.049). Small against self-contained is unresolved: 0.005 (−0.003 to 0.013). Leaving out "Incorrect Refusal" marks changes none of these conclusions (main gain 0.042, 0.022 to 0.061).

### Findings that cut the other way

- **Much of the gain may be strictness.** Small claims catch more bad sentences and raise more false alarms. On the ranking measure, which ignores strictness, the methods are close: 0.788 against 0.770. We planned no interval for that difference. For summaries alone it leans the other way, 0.825 against 0.835.
- **The gain is unresolved for question answering:** 0.018 (−0.008 to 0.045). It comes mostly from summaries: 0.067 (0.050 to 0.084). This split is exploratory.
- **Whole sentences came closer on the gaps between systems.** Average squared error for one pass was 0.0017, against 0.0038 for small claims. This comparison was not a planned test and has no interval.
- **About half of the sentences small claims flag were not marked by people.**

### Bias matters more than rerun noise

Average squared error of the evaluator's gap between two systems, against the human gap on these 68 questions:

| Small claims | Consistent error | Rerun noise | Total | Wrong winners expected, of 15 |
| --- | --- | --- | --- | --- |
| One pass | 0.00287 | 0.00092 | 0.00379 | 1.61 |
| Re-split | 0.00287 | 0.00046 | 0.00333 | 1.21 |
| Re-check, equal tokens | 0.00287 | 0.00051 | 0.00338 | 1.25 |
| Re-check, equal seconds | 0.00287 | 0.00031 | 0.00317 | 0.97 |

![Consistent error and rerun noise](figures/errors.png)

- **Consistent error is 76% of the one-pass total** for small claims, 67% for self-contained claims and 61% for whole sentences. More passes cannot remove it.
- **The primary result matters little for agreement with people.** Re-splitting cut rerun noise 10% more than re-checking, but total error by only 1.6% more.
- **One pass already ranks clearly different systems correctly.** Among the 9 pairs where the human gap excludes zero, 0.05 wrong winners are expected. The mistakes are almost all in pairs that people cannot separate either.
- **Small claims understate large gaps.** For every pair of a GPT model with an open model, the evaluator's gap was smaller than the human gap. The interval for the difference excludes zero in 4 of these 8 pairs.

## Budget test

Method: [BUDGET.md](BUDGET.md). **This is for expensive questions,** where a new question costs as much as five passes. Small claims, cost in tokens. Error is measured on held-out questions.

| | Budget 1 (main) | Budget 3 (second) |
| --- | --- | --- |
| **Planner error over more questions** | **0.768 (0.698 to 0.845)** | **0.860 (0.778 to 0.951)** |
| Always 3 splits, over more questions | 0.781 | 0.878 |
| Always 3 checks, over more questions | 0.890 | 0.922 |
| Questions: planner, more questions | 4.2, 5 | 12.9, 17 |
| Squared error against people: planner, more questions | 0.0202, 0.0252 | 0.0083, 0.0091 |
| Planner's most common design | 2 splits, 2 checks | 2 splits, 2 checks |

- **When questions are expensive, fewer questions with repeats beat more questions** in both planned comparisons. Error against people also fell, by 0.0050 (0.0036 to 0.0065) and 0.0008 (0.0003 to 0.0012).
- **Planning itself added little.** Always using three splits did nearly as well as the planner. This comparison has no interval.
- **Part of the budget-1 gain may be rounding,** since more questions leaves 12% of that budget unspent. The smaller gain at budget 3 does not have this problem.

**Other settings, descriptive only**

- **Cheap questions:** in tokens, when a question costs nothing or one pass, the planner nearly always chose more questions until all 34 were used, and gained nothing over that. After that, repeats help.
- **Cost in seconds:** repeats helped even when questions were free, mostly as extra checks.
- **Self-contained claims** gave similar results: 0.784 and 0.876 at a question price of 5.
- **Reading the checker's probability** instead of repeating verdicts would save about 80% of token cost at equal noise, or 66% of time.

## Checks on the second and third analyses

Both scripts ran once, unchanged, after the lock. Separate code recalculated the balanced accuracy, the main gain and the bias and noise split, and matched to the digits shown. A random replay with its own divisions gave 0.773 and 0.856 for the two planned budget comparisons, against 0.768 and 0.860.

## Error analysis (exploratory)

See [section 4 of the report](REPORT.md#4-why-does-the-evaluator-disagree-with-people) and the [output](../experiments/results/exploratory_errors.txt). It was written after the labels were opened. The planned hand review was done by an AI model (Codex) and then read and endorsed by the author, so it does not count as an independent human review.
