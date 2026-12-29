# Comparison with human labels

**Draft for review, 29 December 2026. Not locked.** The primary result is known. Scores have not been compared with any human label. Before now we had seen only label totals, a few example spans and checks that the file loads.

A stable evaluator can still be wrong. This analysis asks how well the saved scores match people, and whether that depends on claim size or on where extra passes are spent. It needs no new model runs.

## Labels

A sentence is **bad** if it shares a letter or digit with any span a person marked as unsupported. An answer's human score is its share of sentences that are not bad. All 68 questions, 408 answers and three methods are used.

## Main question

**Do small claims match human labels better than whole sentences?**

- **Measure:** balanced accuracy, the average of the share of bad sentences flagged and the share of good sentences passed. Chance is 0.5. Flagging more sentences does not raise it by itself, which matters because small claims are stricter.
- **What is scored:** one random run. A sentence counts as flagged with probability one minus its support, averaged over the six splits.
- **Decision:** the 95% interval for small minus sentence. Above zero, small claims agree better. Below zero, whole sentences do. Otherwise unresolved.
- **Interval:** jackknife, leaving out one question at a time for both methods together.

## Also reported

1. **Other methods.** Self-contained minus sentence, and small minus self-contained. These are secondary and not adjusted for multiple comparisons.
2. **Other measures,** for each method: precision, recall, F1, and the chance that a good sentence has more support than a bad one. Precision and F1 are computed from **expected confusion counts**, added up over all sentences. They are ratios of expected counts, not the average precision or F1 of many separate runs. The last measure ignores strictness. If it disagrees with the main result, we say so.
3. **System gaps.** For each of the 15 pairs, the evaluator's gap minus the human gap, with a paired interval.
4. **Bias beside noise.** Averaged over pairs, squared error against people for these 68 questions splits into two parts:

   ```text
   squared error = (average evaluator gap − human gap)² + rerun noise
   ```

   The first part is corrected for having only six splits, so it can fall slightly below zero. Rerun noise is shown for one pass, for re-splitting, and for re-checking at token and time costs. This shows whether extra passes help much, or whether bias dominates.
5. **Wrong winners.** The expected number of pairs where one rerun prefers the system people do not. Shown for all untied pairs, and for pairs where the human gap's own interval excludes zero. It treats rerun noise as normal, which was checked as described below.

**Repeated without "Incorrect Refusal" spans,** since those mark an unhelpful answer more than a false statement. **By task** is exploratory.

## How it was tested

- Unit tests compare the formulas with hand calculations and with simulated reruns. A rehearsal runs the real script on invented answers, marks and scores.
- `scripts/simulate_labels.py` runs 4,000 invented studies in each of six scenarios. Limits were set before the first run: at least 92.5% coverage, and at most 7.5% of studies favouring the wrong method. Coverage was 94.1% to 95.6%, and at most 1.6% favoured the wrong method.
- **Normal approximation for wrong winners:** `scripts/audit_normal.py` simulated 20,000 reruns from the saved scores for all 15 pairs, all three methods and up to four designs, without opening labels. Thresholds ran from two standard deviations below the average gap to two above, which covers very close pairs. The largest error in a probability was 0.011, against a limit of 0.02 set beforehand.
- In the invented studies the interval was 0.013 to 0.022 wide, and a true difference of 0.016 was found 94% of the time. Real data will probably vary more.

## Limits

- People disagreed too. They matched each other at F1 0.78 before resolving differences, and had seen an automatic detector's output. Perfect agreement is not expected.
- One marked word makes a whole sentence bad, and long sentences are more likely to be marked.
- The bias and noise split describes these 68 questions, not all questions.
- The benchmark is public, so the model may have seen it.

## Before any label is opened

1. Review this page, then lock it with `scripts/freeze_labels.py`. The lock covers this page, the [budget test](BUDGET.md), the code for both, the first lock and the saved scores.
2. The budget test also uses human gaps, so it is locked at the same time.
3. The hand review of 50 disagreements and 50 random sentences comes afterwards. It explains the result and does not change it.
