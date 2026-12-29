# Held-out budget test

**Locked on 29 December 2026, before its results were seen.** The primary result was known. No score had been compared with a human label.

**Question: with a fixed budget, is it better to test more questions, split again or check again, and can a small planning study tell you which?** It needs no new model runs.

## Method

1. **Divide** the 68 questions into two halves of 34, balanced by task.
2. **Plan** on one half. Estimate question, splitting and checking noise and the costs, averaged over the 15 system pairs. Pick the number of questions, splits (up to 3) and checks (up to 3) with the least expected error.
3. **Test** on the other half. The design uses up to three splits. Its error is measured against the evaluator's gap from the other three splits on all 34 questions, and separately against the human gap.
4. **Swap** the halves and repeat over 200 divisions, with splits shuffled each time.

The expected squared error is worked out exactly over which questions are drawn and how checks fall, instead of by random replay. It matches 6,000 random replays in the tests.

| Compared with | Splits | Checks |
| --- | --- | --- |
| More questions | 1 | 1 |
| Repeat splits | 3 | 1 |
| Repeat checks | 1 | 3 |

Each uses as many questions as the budget allows, up to 34. Leftover budget is not spent.

- **Budgets:** 0.25, 0.5, 1, 2 and 3 times the cost of one pass over the half.
- **Price of a new question:** 0, 1 or 5 passes. This stands for writing, collecting or labelling it.

## Main comparison

**Small claims, cost in tokens, a new question costing 5 passes, and a budget of 1.** The result is the planner's error divided by the error of spending on more questions, against the evaluator's own reference. Below 1, planning helps. Above 1, it hurts. An interval that includes 1 is unresolved.

**This is an expensive-question scenario.** A new question costs five times as much as evaluating it once, as when each one must be written or labelled by hand. It says nothing about benchmarks where more questions are nearly free. The numbers of questions are small:

| Strategy | Cost per question, in passes | Questions at budget 1 (34 passes) | Questions at budget 3 (102 passes) |
| --- | --- | --- | --- |
| More questions | 6.0 | 5 | 17 |
| Repeat splits | 8.0 | 4 | 12 |
| Repeat checks | 7.4 | 4 | 13 |
| Planner | 6.0 to 12.2 | 2 to 5 | 8 to 17 |

These use average token costs from the main run. Counts can differ by one between halves.

**Rounding helps the planner at budget 1.** More questions spends 30 of 34 passes, because a sixth question does not fit. One split with two checks also affords five questions and spends 33.5. So part of any gain there may come from using leftover budget.

**Second comparison: the same with a budget of 3.** More questions then affords 17 and spends everything. If the two comparisons disagree, we report both and do not claim that planning helps in general. They are not adjusted for multiple comparisons.

Every other setting is descriptive. We report it but draw no conclusion from its interval alone. The other analyses are small claims in seconds and self-contained claims in tokens.

The script also reports the cost saved by reading the checker's probability instead of repeating verdicts.

## Two changes from the frozen plan

Both were made on invented data, before this test's results on real scores were seen. The [amendment record](AMENDMENTS.md) has every failed check.

- **Interval.** The [methodology](METHODOLOGY.md) planned 2,000 bootstrap samples. In simulation those intervals held the truth as little as 21% of the time, because copied questions add noise inside the squared errors. We use the leave-one-question-out jackknife from the primary analysis. The `bootstrap_draws` value in the settings file is unused.
- **Main setting.** The first choice was a question price of 1. There the planner sits on the edge between two designs, and the jackknife held the truth only 35% to 98% of the time. At a price of 5 it held the truth 94% to 99% of the time in all four scenarios. This is also where repeats have a real chance of paying off.

Run `scripts/simulate_budget.py` to repeat this. The limit of 92.5% was set before the first run. The three rows at price 1 that miss it are still shown.

## Limits

- The halves reuse the same 68 questions, so the 200 divisions are not 200 separate studies.
- The reference has its own splitting noise. It adds the same amount to every design's error, which pulls ratios slightly towards 1.
- With at most three splits and three checks, the planner cannot find designs with more repeats.
- The same design is used for all system pairs.
