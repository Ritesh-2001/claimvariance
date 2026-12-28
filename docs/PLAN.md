# Work plan

Times are part-time estimates until the pilot is done. **The first full result is due around week 4.** Later weeks add checks and the write-up.

| Week | Work | Finished when |
| --- | --- | --- |
| **1** | Finish the literature checks. Build the loader, sentence rules, prompts and saved runs | Tests pass on invented examples, including bad IDs, empty claims and failed calls |
| **2** | Pilot on 10 training prompts. Repeat the primary simulation with pilot-like settings | The pilot questions below are answered |
| **3** | Freeze the protocol and start the main run | Hashes are recorded and the run is approved |
| **4** | Finish the runs, then compute the primary result | Every planned call is complete or logged as failed |
| **5 to 6** | Human agreement, claim size, budget test and wording study | An independent recalculation matches |
| **7 to 8** | Hand review, report, figures and reproduction guide | A clean offline rerun gives the same results |

## Pilot questions

- **Does re-splitting change scores?** Look at score changes, not text differences. If scores barely move, make wording noise the main question before freezing.
- **Do verdict probabilities match sampled verdicts?** If not, use real repeated checks and recalculate costs.
- **Do more than 5% of splits fail to parse?** Fix the prompt and repeat the pilot.
- **Would the main run take over 40 hours?** Drop to four splits before cutting questions.

## Open decision: how to charge for checking

Every check needs the evidence, so the answer depends on whether each check pays to read it again. These are rough estimates from the study's prompt lengths, assuming 2.5 claims per sentence. No model was run.

| Cost rule | Split cost ÷ check cost | Re-splitting wins if splitting noise ÷ checking noise is above |
| --- | --- | --- |
| Tokens, evidence read again for every claim (current) | 0.06 | 0.03 |
| Tokens, evidence read once per checking pass | 0.50 | 0.20 |
| Assumed local speed, evidence read once | 3.4 | 0.63 |

Under the current rule re-splitting would win almost automatically, so the primary question would test very little. **Proposed:** charge for the evidence once per checking pass, report measured time as a second result, and show the outcome across all cost ratios. Decide before the freeze.

## Main risks

| Risk | Response |
| --- | --- |
| Someone has published the same study | Finish the literature checks first. If so, treat it as a replication target |
| The primary result is unresolved | Report it. The noise estimates and cost curve are still useful |
| The evaluator disagrees too much with people | Report that beside every noise result. Repeat a subset with the 27B as exploratory |
| Costs depend on hardware or pricing | Report the result across a range of cost ratios |

## Needs approval

- Downloading original RAGTruth for the pilot
- Adding MLX-LM and running any model
- Publishing. RAGTruth++ states no licence, so ask its authors about terms first

## Decision log

- **28 December 2026:** Start a new project instead of extending TraceFault.
- **28 December 2026:** Use RAGTruth++, because the original labels marked 86 spans where re-annotation found 865.
- **28 December 2026:** Score by sentence. Leave out adaptive allocation.
- **28 December 2026:** Drop the test of whether splitting exceeds half of the noise. The cutoff was arbitrary.
- **28 December 2026:** Make re-splitting versus re-checking at equal cost the primary question. This replaces a comparison of probability and sampled verdicts, whose direction follows from theory.
- **28 December 2026:** Record technical failures as missing instead of unsupported.
- **28 December 2026:** Sentence rules keep citations such as (Passage 2) with the sentence before. This was changed after reading unlabelled study answers.
- **28 December 2026:** Use a jackknife interval for the primary ratio. It covered better than a percentile bootstrap on invented data.

No study question had been run and no human scores by system had been computed when these decisions were made. For later changes, record the date, reason, whether results had been seen and which hashes changed.
