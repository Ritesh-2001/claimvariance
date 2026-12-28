# Methodology

**Draft before the pilot.** The [planning values](../experiments/configs/design.toml) are provisional. Everything here is frozen before the model sees a study question.

## 1. Data

The study uses RAGTruth++: 68 prompts (39 question answering, 29 summaries), each answered by the same six models. That gives 408 answers, 15 paired system comparisons and 865 human-marked unsupported spans. The six are GPT-4, GPT-3.5, Mistral 7B and Llama 2 at 7B, 13B and 70B.

- `scripts/check_data.py` checks IDs, span positions, duplicates and pairing. The local copy passes, and no two prompts have near-duplicate evidence.
- Pilot on ten original RAGTruth training prompts, after approval to download them. Block any that overlap with the study prompts.
- Keep human labels and system names out of model inputs, and keep labels sealed until all planned runs finish.

So far we have seen only the structure, total label counts, a few example spans and some unlabelled answer text.

## 2. Evaluator

1. **Cut into sentences** with fixed rules. This gives 2,305 sentences, a median of 5 per answer. We checked the rules on the study answers without looking at their labels.
2. **Split.** The model sees the question and the whole answer with numbered sentences, and lists the claims in each. It does not see the evidence, so it cannot quietly correct a claim.
3. **Check.** The model sees the evidence and one claim, and replies with one token: Yes or No. Greetings and headings make no claim, so the checker is told to answer Yes.
4. **Score.** A sentence passes if all its claims pass. The answer's score is the share of sentences that pass.

| Method | Unit checked |
| --- | --- |
| Small, primary | One fact per claim |
| Self-contained | A claim with the names, conditions and dates needed to stand alone |
| Sentence | The original sentence, with no splitting |

Scoring by sentence gives every method and the human labels the same unit. Methods that produce more claims are stricter under this rule, so we also report claim counts and the share of claims supported.

**Missed content.** If a sentence yields no claims, or is marked as having nothing to check, we check the original sentence and count that cost. We report how often this happens.

**Technical failures.** Retry an unreadable or cut-off split once with a new logged seed, then check the original sentences instead. Retry a call that crashes once. If it still fails, mark the score as **missing, not unsupported**. Leave that question out of the primary analysis for all systems, and report how results change if missing checks all pass or all fail. Stop and fix the evaluator if more than 5% of questions are affected.

## 3. Measuring noise

Qwen3.5-9B does both steps at temperature 0.7. Each answer gets six independent splits for each of the two splitting methods.

Checking needs one pass per claim. The model's probability of "supported" gives the exact noise that repeated verdicts would show. If `q` is a sentence's pass probability, the product over its claims, then for `S` sentences:

```text
mean score     = sum of q / S
checking noise = sum of q(1 − q) / S²
```

The pilot tests this against real sampled verdicts. It applies only to one-token verdicts. A checker that writes out reasoning needs real repeats.

For a pair of systems, with noise summed over both:

- **D, splitting noise:** variance of the mean score across an answer's six splits
- **V, checking noise:** the formula above, averaged over splits
- **Q, question variation:** variance of the true gap from question to question

With `n` questions, `k` splits and `m` checks per split:

```text
variance of gap = [Q × f + D/k + V/(k × m)] / n
cost            = n × [a + k × (b + m × c)]
```

`a`, `b` and `c` are the costs of a question, a split and a checking pass. `f` is 1 when the target is all similar questions, and `1 − n/N` when it is a fixed set of `N`. Once all 68 are used, `f` is 0 and only evaluator noise is left.

## 4. Primary analysis

Use all 68 questions and small claims. The budget is twice the cost of one split plus one check.

| Option | Splits | Checks per split | Noise per question |
| --- | --- | --- | --- |
| Re-split | 2 | 1 | (D + V) / 2 |
| Re-check | 1 | 2 + b/c | D + V / (2 + b/c) |

**Result:** re-split noise divided by re-check noise, using D and V averaged equally over the 15 system pairs.

**Decision rule implied by the formulas:** re-splitting wins when

```text
D / V  >  r / (2 + r),   where r = b / c
```

For example, if a split costs the same as a checking pass, re-splitting wins once splitting noise exceeds a third of checking noise.

- **Cost** is input plus output tokens, including retries and fallbacks. A checking pass pays for the evidence once, because a tool can keep it in memory, plus the rest of each check. Repeat with measured seconds, and plot the result against `r`, because prompt caching and pricing change it.
- **Verdict:** re-split if the interval is below 1, re-check if it is above 1, similar if it lies between 0.90 and 1.11 and includes 1, and otherwise unresolved. The 10% margin was chosen after the pilot and before any study question was run.
- **Part checks:** `2 + b/c` may not be a whole number. Treat it as an average across questions, and also report the whole numbers on either side.
- **Interval:** leave out one question at a time, recalculate noise and cost, and build a 95% interval on the log ratio (a jackknife with a t quantile). Near-duplicate questions are left out together.
- **Secondary budget:** repeat at three times one pass.

This is an analysis of noise only. Both options have the same average score, so they share any consistent error and human labels cannot tell them apart.

## 5. Secondary analyses

**Sources of noise.** Report D / (D + V) for one split and one check, with an interval.

**Agreement with humans.** A sentence is unsupported if it overlaps a human-marked span. Report precision, recall, F1 and balanced accuracy by sentence, plus the error and wrong-winner rate across the 15 system gaps. Put squared bias beside noise, so a stable but wrong method cannot look good. Repeat without "Incorrect Refusal" spans.

**Claim size.** Compare the three methods on noise, missed content and human agreement. Whole sentences have no splitting noise by design.

**Questions or repeats.** Test the budget planner on held-out questions:

1. Divide the questions into two halves of 34, balanced by task. Estimate noise and choose a design on one half.
2. Replay that design on the other half with up to three splits, and compare it with the human gap and with the other three splits.
3. Swap halves and repeat over 200 divisions.
4. Compare with one pass on as many questions as possible, repeated splits only, and repeated checks only.
5. Vary the price of a new question between 0, 1 and 5 times the cost of one pass.

The 200 divisions reuse the same questions, so their spread is not a confidence interval. Intervals use 2,000 bootstrap samples of questions and repeat the whole procedure.

**Reading probabilities.** Report the cost saved at equal noise when `V` is removed at the price of one check.

**Exploratory.** Three split wordings crossed with three check wordings at temperature 0, on 34 questions. Three wordings are too few for a variance estimate, so report score ranges and changes in ranking.

## 6. Precision

- In simulation, the splitting-share interval is about 1 to 3 points wide with 68 questions and six splits, and covers the reference value 94% to 95% of the time. Real data will probably vary more.
- If the gap varies by 20 points between questions, 68 questions detect a true five-point gap about 54% of the time. Many close pairs will stay unresolved.
- The primary analysis was tested on 1,000 invented studies in each of nine scenarios, with uneven costs and missed content. Two of them copy the noise and costs of the [pilot](PILOT.md). Its interval covered the reference ratio 93.2% to 95.3% of the time. A percentile bootstrap covered slightly less, so we chose the jackknife.
- At most 0.1% of invented studies favoured the wrong option. With pilot-like noise and token costs, 6% were unresolved. With pilot-like time costs, none were. Run it with `uv run python scripts/simulate_primary.py`.

## 7. Safeguards

- Freeze and hash prompts, settings, sentence rules, data, code and the primary analysis.
- Finish all planned runs before joining human labels.
- Log the model revision, seed, tokens, time and failures for every call, outside Git.
- Treat dataset text as untrusted and escape model control tokens.
- Review 50 random disagreements and 50 random sentences by hand.
- Date every later change, and say whether results had been seen.

## 8. Limits

- There are 68 questions, two tasks, English text and one evaluator model.
- Human reviewers saw an automatic detector's output, and agreed with each other at F1 0.78 before resolving differences.
- The evidence is supplied in full, which may favour some claim sizes.
- Noise depends on temperature. Checking can be recalculated at others, but splitting is measured at one.
- The benchmark is public, so the model may have seen it.
