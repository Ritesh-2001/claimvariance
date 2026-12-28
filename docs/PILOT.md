# Pilot report

**28 December 2026.** Qwen3.5-9B (4-bit, local) on 10 original RAGTruth training prompts, with 20 answers from GPT-3.5 and Llama 2 7B. No study prompt and no human label was used. **These are planning numbers, not results.**

## Did it pass?

| Check | Limit | First pilot | Second pilot |
| --- | --- | --- | --- |
| Splits unreadable at the first try | 5% | 13% | **0.8%** |
| Crashed calls | — | 0 | 0 |
| Answers whose score moves when split again | Scores must move | 90% | **95%** |
| Projected main run | 40 hours | 13.2 hours | **13.2 hours** |

Between the pilots we fixed the split prompt. Qwen had numbered claims instead of sentences, and lost its place in answers with numbered lists. On the same 20 answers, claims flagged as possibly misplaced fell from 229 of 2,377 (9.6%) to 53 of 3,079 (1.7%). The flag is a rough word-overlap rule. We read the 37 different claims still flagged. Nearly all belong where they are and only fill in names from other sentences. Two are real errors, where the points below a heading were listed as the heading's own claims. Rerun with `scripts/audit_placement.py`.

**Do saved probabilities match real sampling?** Yes, in three checks from `scripts/audit_sampling.py`. The first two use 24 uncertain and 8 near-certain sentence checks.

| Check | Result | Limit |
| --- | --- | --- |
| Saved probability against a fresh reading of the whole prompt | Largest gap 0.043, mean −0.007 | 0.05 |
| 2,000 draws per prompt from the model's sampler | Largest z 2.28 | 3.2 |
| 120 real one-token replies on the uncertain checks, each with its own seed | 71 Yes, 75.9 expected, z −1.03 | 1.96 |

An earlier, smaller test missed its limit: chi-square 11.4 against 9.5, with 40 replies on each of four prompts. It reused the same 40 seeds for every prompt, so its errors were not independent. The limits above were set after that test and before this script first ran.

## What it suggests

| Second pilot | Small claims | Self-contained claims |
| --- | --- | --- |
| Splitting noise, standard deviation | 0.082 | 0.080 |
| Checking noise, standard deviation | 0.173 | 0.179 |
| Splitting share of rerun noise | 18% | 17% |
| Noise ratio, cost in tokens | 0.95 (0.81 to 1.06) | 0.97 (0.85 to 1.09) |
| Noise ratio, cost in measured seconds | 1.76 (1.19 to 2.54) | 1.86 (1.33 to 2.65) |

Below 1 favours re-splitting and above 1 favours re-checking. Ranges are rough bootstrap intervals from 10 questions.

- Checking was the noisier step.
- Counting tokens, the two options were close to equal. Counting time, re-checking was better, because splitting writes text and checking does not.
- Mean scores were about 0.61 with claims and 0.79 with whole sentences. A sentence fails if any claim fails, so claim methods are stricter.

## What changed because of the pilot

- The split prompt groups claims under each sentence and hides list numbers.
- Re-checking uses whole numbers of checks. This moved the token ratio for small claims from 0.97 to 0.95.
- The analysis reports the direction of a difference separately from whether it is large enough to matter.
- The [simulation](METHODOLOGY.md#6-precision) now includes pilot-like noise, decision boundaries and missing questions.
