# Methodology

**Frozen on 28 December 2026, after the [pilot](PILOT.md) and before any study question was run.** The [settings file](../experiments/configs/design.toml) is tested against the code. This covers the evaluator and the primary analysis. The secondary analyses in section 5 that use human labels or the budget planner get their own lock before any label is opened.

## 1. Data

The study uses RAGTruth++: 68 prompts (39 question answering, 29 summaries), each answered by the same six models. That gives 408 answers, 15 paired system comparisons and 865 human-marked unsupported spans. The six are GPT-4, GPT-3.5, Mistral 7B and Llama 2 at 7B, 13B and 70B.

- `scripts/check_data.py` checks IDs, span positions, duplicates and pairing. The local copy passes, and no two prompts have near-duplicate evidence.
- The pilot used ten original RAGTruth training prompts. None overlap with the study prompts.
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

**Technical failures.** Retry an unreadable or cut-off split once with a new logged seed, then check the original sentences instead. Retry a call that crashes once. If it still fails, mark the score as **missing, not unsupported**. Leave that question out of the primary analysis for all systems, and call the primary conclusion **provisional**. Report it beside a stress test: fill the missing questions with a copy of each observed question in turn, and take the widest interval. A conclusion that does not survive this is reported as unresolved. Stop and fix the evaluator if more than 5% of questions are affected.

## 3. Measuring noise

Qwen3.5-9B does both steps at temperature 0.7. Each answer gets six independent splits for each of the two splitting methods.

Checking needs one pass per claim. The model's probability of "supported" gives the exact noise that repeated verdicts would show. If `q` is a sentence's pass probability, the product over its claims, then for `S` sentences:

```text
mean score     = sum of q / S
checking noise = sum of q(1 − q) / S²
```

The pilot checked this against real sampled verdicts. It applies only to one-token verdicts. A checker that writes out reasoning needs real repeats.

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
| Re-check | 1 | 2 + b/c on average | D + V × average of 1/checks |

**Whole checks.** Nobody can run 2.46 checks. When `2 + b/c` is not whole, questions are randomly given the number below or above it, the same for both systems, so the expected cost is equal. At 2.46, 54% of questions get two checks and 46% get three. This gives slightly more noise than dividing `V` by 2.46, which we report only for reference.

**Result:** the ratio of variances, re-split over re-check, using D and V averaged equally over the 15 system pairs.

**Rule of thumb,** exact when `2 + b/c` is whole: re-splitting wins when

```text
D / V  >  r / (2 + r),   where r = b / c
```

For example, if a split costs the same as a checking pass, re-splitting wins once splitting noise exceeds a third of checking noise.

- **Cost** is input plus output tokens, including retries and fallbacks. A checking pass pays for the evidence once, because a tool can keep it in memory, plus the rest of each check. Repeat with measured seconds, and plot the result against `r`, because prompt caching and pricing change it.
- **Direction:** re-splitting has less noise if the interval is below 1, and re-checking if it is above 1. Otherwise unresolved.
- **Size,** reported separately: similar if the whole interval lies between 0.90 and 1.11, meaningful if it lies wholly outside, and otherwise unresolved. So 0.94 to 0.99 means re-splitting is better, but by too little to matter.
- **Margin:** a variance ratio of 0.90 is about 5% less standard error, or about a tenth fewer passes for the same precision. We treat less than that as not worth changing a design for. It was chosen after the pilot and before any study question was run. We also report margins of 0.95 and 0.85.
- **Interval:** leave out one question at a time, recalculate noise and cost, and build a 95% interval on the log ratio (a jackknife with a t quantile). Near-duplicate questions are left out together.
- **Secondary budget:** repeat at three times one pass.

This is an analysis of noise only. Both options have the same expected score, so they share any consistent error. Their different noise can still put one closer to the human labels in a given run. Human agreement therefore cannot show which has less bias, and we report realized error against the labels separately.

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
- The primary analysis was tested on 2,000 invented studies in each of 16 scenarios, and 20,000 where the true ratio was chosen exactly. Some copy the pilot's noise and costs, and some sit exactly on a decision boundary. Run it with `uv run python scripts/simulate_primary.py`.
- **With no missing questions,** the interval covered the true ratio 93.7% to 95.8% of the time. The precise rows put it at about 94%, so the nominal 95% interval is slightly too narrow. A percentile bootstrap covered slightly less in an earlier version, so we chose the jackknife.
- **Pilot-like noise, cost in tokens** (true ratio 0.94): 72% of studies found the right direction, 48% called the difference similar, and none were wrong on either.
- **Exactly on a boundary,** a firm answer was wrong 6.0% to 6.2% of the time, with a simulation error of about ±0.3 points. This misses the 5% limit we set beforehand, and simulation error does not explain it. In a separate run of 40,000 studies per row, the interval sat wholly above the truth 4.4% to 4.7% of the time and wholly below it 1.4% to 1.5%, against 2.5% each if it were exact. So **a narrow result in favour of re-checking deserves more caution.** We kept the method and report its real error rate.
- **Missing questions are a real weakness.** With the three noisiest questions removed, the most the 5% rule allows, coverage fell to 82%. The stress test in section 2 raised it to 97.7%. It assumes that a missing question is no more extreme than the most extreme one observed. The pilot had no crashes.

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
