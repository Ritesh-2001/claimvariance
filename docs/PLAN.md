# Work plan

Times are part-time estimates until the pilot is done. **The first full result is due around week 4.** Later weeks add checks and the write-up.

| Week | Work | Finished when |
| --- | --- | --- |
| **1** | Finish the literature checks. Build the loader, sentence rules, prompts and saved runs | Tests pass on invented examples, including bad IDs, empty claims and failed calls |
| **2** | Pilot on 10 training prompts. Repeat the primary simulation with pilot-like settings | The pilot questions below are answered |
| **3** | Freeze the evaluator and primary analysis, then start the main run | Hashes are recorded and the run is approved |
| **4** | Finish the runs, then compute the primary result | Every planned call is complete or logged as failed |
| **5 to 6** | Lock the secondary analyses, then human agreement, claim size, budget test and wording study | An independent recalculation matches |
| **7 to 8** | Hand review, report, figures and reproduction guide | A clean offline rerun gives the same results |

## Pilot questions

- **Does re-splitting change scores?** Look at score changes, not text differences. If scores barely move, make wording noise the main question before freezing.
- **Do verdict probabilities match sampled verdicts?** If not, use real repeated checks and recalculate costs.
- **Do more than 5% of splits fail to parse?** Fix the prompt and repeat the pilot.
- **Would the main run take over 40 hours?** Drop to four splits before cutting questions.

## Why the cost rule matters

The winner depends on what a checking pass costs. These are rough estimates from the study's prompt lengths, assuming 2.5 claims per sentence.

| Cost rule | Split cost ÷ check cost | Re-splitting wins if splitting noise ÷ checking noise is above |
| --- | --- | --- |
| Tokens, evidence charged for every claim | 0.06 | 0.03 |
| **Tokens, evidence charged once per checking pass (chosen)** | 0.50 | 0.20 |
| Assumed local speed, evidence read once | 3.4 | 0.63 |

Under the first rule re-splitting would win almost automatically. We report measured time as a second result and show the outcome across all cost ratios.

## Main risks

| Risk | Response |
| --- | --- |
| Someone has published the same study | Finish the literature checks first. If so, treat it as a replication target |
| The primary result is unresolved | Report it. The noise estimates and cost curve are still useful |
| The evaluator disagrees too much with people | Report that beside every noise result. Repeat a subset with the 27B as exploratory |
| Costs depend on hardware or pricing | Report the result across a range of cost ratios |

## Needs approval

- Downloading any other model or dataset
- Publishing any RAGTruth++ text. It states no licence, so ask its authors about terms first

## Decision log

- **28 December 2026:** Start a new project instead of extending TraceFault.
- **28 December 2026:** Use RAGTruth++, because the original labels marked 86 spans where re-annotation found 865.
- **28 December 2026:** Score by sentence. Leave out adaptive allocation.
- **28 December 2026:** Drop the test of whether splitting exceeds half of the noise. The cutoff was arbitrary.
- **28 December 2026:** Make re-splitting versus re-checking at equal cost the primary question. This replaces a comparison of probability and sampled verdicts, whose direction follows from theory.
- **28 December 2026:** Record technical failures as missing instead of unsupported.
- **28 December 2026:** Sentence rules keep citations such as (Passage 2) with the sentence before. This was changed after reading unlabelled study answers.
- **28 December 2026:** Charge for the evidence once per checking pass. Approved before any model had run.
- **28 December 2026:** Use Qwen3.5-9B for the pilot and main run. Qwen has released no newer model of that size. Larger, newer ones are left for a later second-checker test.
- **28 December 2026:** First pilot: 13% of splits were unreadable at the first try, and about 1 claim in 10 landed on the wrong sentence in answers with numbered lists. The split prompt now groups claims under each sentence and hides list numbers. Repeating the pilot.
- **28 December 2026:** The second pilot passed every limit, see the [pilot report](PILOT.md). Add a "similar" verdict with a 10% margin, chosen from pilot-like simulations. No study question had been run.
- **28 December 2026:** Use a jackknife interval for the primary ratio. It covered better than a percentile bootstrap on invented data.
- **28 December 2026:** Changes after a pre-freeze review, with no study question run: buy whole numbers of checks at equal expected cost, replace the single verdict from earlier today with separate direction and size, and report margins of 0.95 and 0.85 beside 0.90.
- **28 December 2026:** Drop the plan to recalculate with missing checks all passing or all failing. It cannot show the splitting noise a failed question would have had. Any missing question makes the conclusion provisional and triggers a stress test instead.
- **28 December 2026:** Lock the human-label and budget-planner analyses separately, before any label is opened. The wording study is exploratory, is not part of the main run, and comes after the primary result.
- **28 December 2026:** Measured the interval's error rate at decision boundaries with 20,000 or more studies per row. It is about 6%, not the nominal 5%. Kept the method and reported the rate.
- **28 December 2026:** Froze the evaluator and primary analysis, with the 10% margin approved. Hashes are in [protocol.lock.json](protocol.lock.json).
- **29 December 2026:** Main run complete and [primary result](RESULTS.md) computed. The frozen files did not change. No human label had been opened.
- **29 December 2026:** Wrote the [human-label analysis](LABELS.md) after seeing the primary result and before comparing any score with a label. The main question is small claims against whole sentences on balanced accuracy. Intervals use the same jackknife as the primary analysis.
- **29 December 2026:** Wrote the [held-out budget test](BUDGET.md). It replaces the planned bootstrap with a jackknife, because the bootstrap failed in simulation, and sets the main question price at 5 passes. Decided on invented data, after the primary result and before any label was compared.
- **29 December 2026:** Added a second planned budget comparison at three times the budget, and collected all failed checks in [one record](AMENDMENTS.md). Then locked the label analysis and budget test together in [labels.lock.json](labels.lock.json), before opening the labels.
- **29 December 2026:** Opened the human labels after the second lock was public, and ran both analyses once without changes. [Results](RESULTS.md).
- **29 December 2026:** The planned hand review was replaced by an AI review (Codex) that the author read and endorsed. It read excerpts of long passages. It is reported as that, not as an independent human review. Added an exploratory error analysis after seeing all results.
- **29 December 2026:** Leave the prompt-wording study out of version 1. It needs new model runs and would not change the main findings.

For every decision dated 28 December, no study question had been run and no human scores by system had been computed. For later changes, record the date, reason, whether results had been seen and which hashes changed.
