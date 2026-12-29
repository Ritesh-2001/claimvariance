# Amendments and failed checks

Everything that missed a limit or changed a plan, up to the second lock on 29 December 2026. Later changes go in the [decision log](PLAN.md#decision-log). No score had been compared with a human label when any of these were decided.

## Before the first lock (no study question had been run)

| What happened | What we did |
| --- | --- |
| **First pilot failed.** 13% of splits were unreadable at the first try, against a 5% limit. 9.6% of claims were flagged as possibly on the wrong sentence | Changed the split prompt and repeated the pilot. It passed at 0.8%, with 1.7% flagged |
| **First sampling test failed.** Chi-square 11.4 against 9.5, with the same 40 seeds reused for every prompt | Repeated with independent seeds and limits set beforehand. All three checks passed |
| **Fractional checks.** The first formula allowed 2.46 checks | Used a random mix of whole numbers. The pilot token ratio moved from 0.97 to 0.95 |
| **Single verdict** hid small but certain differences | Reported direction and size separately. The 10% margin was chosen after the pilot |
| **Boundary error rate** was 6.0% to 6.2%, against a 5% limit. We first blamed simulation error, and 20,000 studies per row showed that was wrong | Kept the method and reported its real error rate |
| **Missing questions.** With the three noisiest missing, coverage was 82% | Added a stress test (97.7%). No question was missing in the main run |
| **All-pass and all-fail check** for missing scores was planned | Dropped, because it cannot show splitting noise |

## Before the second lock (the primary result was known)

**The planned bootstrap for the [budget test](BUDGET.md) failed.** Coverage of the error ratio, with 1,200 invented studies per row, 20 divisions and 300 draws. The limit was 92.5%, for both the ratio and the difference in human error.

| Scenario | Price 1, budget 1 (main at the time) | Free questions, budget 3 | Price 5, budget 1 |
| --- | --- | --- | --- |
| Like the primary result, tokens | 95.8% | **88.4%** | 97.5% |
| Like the primary result, seconds | **69.2%** | **21.0%** | 96.7% |
| Questions alike | **60.2%** | **87.0%** | 92.8% |
| Noisy splits, more bias | 97.9% | 99.5%, human difference **69.0%** | 93.8% |

**The jackknife that replaced it** still fails at a question price of 1. First run, 1,200 studies per row and 200 divisions:

| Scenario | Price 1, budget 1 (main at the time) | Free questions, budget 3 | Price 5, budget 1 |
| --- | --- | --- | --- |
| Like the primary result, tokens | **34.8%** | 96.7% | 98.4% |
| Like the primary result, seconds | **89.1%** | 95.6% | 99.2% |
| Questions alike | 98.1% | 97.5% | 94.6% |
| Noisy splits, more bias | **86.7%** | 99.3% | 96.6% |

**So the main setting moved** from a question price of 1 to a price of 5. This was chosen because the interval works there, and because it is where repeats could pay off. It was not chosen from any real result of this test.

**A second comparison was added** at price 5 and budget 3, because the main one affords only about five questions and favours the planner through rounding. Its coverage was 93.5% to 97.1%.

**Dry run.** Both scripts were run on the real scores with random invented marks, to catch crashes. The output was hidden, and only the line count and the absence of invalid numbers were read.
