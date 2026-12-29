# Primary result

**29 December 2026.** Qwen3.5-9B on all 68 RAGTruth++ questions and 408 answers, under the [frozen protocol](protocol.lock.json). No human label had been opened when this was written.

**Counting tokens, splitting again reduced noise more than checking again. Counting measured time on this laptop, checking again won.**

| Analysis | Noise ratio (95% interval) | Less noise | Difference at the 10% margin |
| --- | --- | --- | --- |
| **Primary: small claims, tokens, two passes** | **0.897 (0.856 to 0.941)** | **Re-split** | Unresolved |
| Small claims, measured seconds, two passes | 1.510 (1.337 to 1.705) | Re-check | Meaningful |
| Small claims, tokens, three passes | 0.778 (0.719 to 0.843) | Re-split | Meaningful |
| Self-contained claims, tokens, two passes | 0.912 (0.882 to 0.943) | Re-split | Unresolved |

The ratio is re-split variance over re-check variance at equal expected cost. Below 1 favours re-splitting. For the primary result, size is meaningful at a 5% margin and similar at a 15% margin. The three other rows are secondary and are not adjusted for multiple comparisons.

## What it means

- **Checking is the noisier step.** Splitting caused 23% (18% to 28%) of rerun noise with small claims, and 22% (19% to 25%) with self-contained claims.
- **Re-splitting can still win,** because a new split also gets fresh checks, and in tokens a split costs only 0.43 of a checking pass.
- **The primary gain is modest.** A ratio of 0.897 is about 5% less standard error, with a range of 3% to 7%. We cannot say whether it passes our 10% margin.
- **Cost decides the winner.** With these noise levels and two passes, re-splitting wins while a split costs less than about 0.88 of a checking pass. In measured time a split cost 5.4 checking passes, because splitting writes text and a check writes one token. The 0.88 is a point estimate worked out after the run.

## Run quality

| Check | Result |
| --- | --- |
| Questions and scores missing | 0 of 68, and 0 of 5,304 |
| Crashed calls | 0 of 34,503 |
| Splits needing a second try | 4 of 4,896 |
| Lowest probability on Yes and No together | 0.995 |
| Sentences that gave no claims or were skipped, small claims | 4.2% |
| Model time | 10.3 hours |

Separate code, sharing nothing with the library, recalculated all four rows from the saved scores and matched to three decimals. The time cost ratio was 5.3 in the first half of the run and 5.5 in the second. The laptop ran partly on battery.

## Limits

- This is about noise, not accuracy. It does not show that either option agrees better with people. That analysis needs its own lock first.
- One model, one temperature, one benchmark and one laptop. The time result depends on the hardware and software.
- In simulation the interval covered the truth about 94% of the time. Its errors leaned towards re-checking, not towards the primary finding.

SHA-256 of the saved run, kept outside Git: `calls.jsonl` c116a365463432d66b342594a4442d09588ba2bb4a42fa241a1703e1ec79199b, `scores.jsonl` 4b59ac76f3189745ca15bdcfde7ee8fe673bc6c19694698f0ba4aaa8f662019f.
