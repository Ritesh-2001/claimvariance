# Pilot report

**28 December 2026.** Qwen3.5-9B (4-bit, local) on 10 original RAGTruth training prompts, with 20 answers from GPT-3.5 and Llama 2 7B. No study prompt and no human label was used. **These are planning numbers, not results.**

## Did it pass?

| Check | Limit | First pilot | Second pilot |
| --- | --- | --- | --- |
| Splits unreadable at the first try | 5% | 13% | **0.8%** |
| Crashed calls | — | 0 | 0 |
| Answers whose score moves when split again | Scores must move | 90% | **95%** |
| Projected main run | 40 hours | 13.2 hours | **13.2 hours** |

Between the pilots we fixed the split prompt. Qwen had numbered claims instead of sentences, and lost its place in answers with numbered lists. In a small test on the same answers, claims that looked misplaced fell from 84 of 797 to 2 of 116. That check is a rough word-overlap rule.

**Do saved probabilities match real sampling?** Yes. On 24 uncertain checks, the model's own sampling probability differed from the saved one by 0.001 on average and 0.043 at most.

## What it suggests

| Second pilot | Small claims | Self-contained claims |
| --- | --- | --- |
| Splitting noise, standard deviation | 0.082 | 0.080 |
| Checking noise, standard deviation | 0.173 | 0.179 |
| Splitting share of rerun noise | 18% | 17% |
| Noise ratio, cost in tokens | 0.97 (0.82 to 1.10) | 1.00 (0.87 to 1.12) |
| Noise ratio, cost in measured seconds | 1.76 (1.19 to 2.54) | 1.86 (1.33 to 2.66) |

Below 1 favours re-splitting and above 1 favours re-checking. Ranges are rough bootstrap intervals from 10 questions.

- Checking was the noisier step.
- Counting tokens, the two options were close to equal. Counting time, re-checking was better, because splitting writes text and checking does not.
- Mean scores were about 0.61 with claims and 0.79 with whole sentences. A sentence fails if any claim fails, so claim methods are stricter.

## What changed because of the pilot

- The split prompt groups claims under each sentence and hides list numbers.
- The primary analysis can now conclude **similar**, when the whole interval lies between 0.90 and 1.11. In 1,000 simulated studies with pilot-like noise and token costs, 72% ended as similar, 21% correctly favoured re-splitting, 6% were unresolved and 0.1% were wrong.
