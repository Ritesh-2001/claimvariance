# Split Again or Check Again? Noise and Bias in a Claim-Based Factuality Evaluator

**Draft report, 29 December 2026.** Code, locked plans and full output are in this repository.

## Summary

Many tools score the factuality of an answer by splitting it into claims and checking each claim with a language model. Both steps change between runs. We measured how much each adds, where a second pass is best spent, and how much repetition helps at all. We used one local model (Qwen3.5-9B) on 408 answers from six systems to 68 shared questions.

1. **The better way to spend a second pass depends on cost.** At equal token cost, splitting again left 10% less rerun variance than checking again (ratio 0.90, 95% interval 0.86 to 0.94). At equal measured time on a laptop, checking again won (1.51, 1.34 to 1.71).
2. **Neither fixes most of the error.** When comparing systems, 76% of the evaluator's squared error against people was consistent from run to run.
3. **Splitting finds more unsupported sentences, and raises more false alarms.** Small claims matched people better than whole sentences on balanced accuracy, 0.69 against 0.65 (gain 0.038, 0.019 to 0.057).
4. **When new questions are expensive, repeats beat more questions.** With a question priced at five passes, a planned design had 23% and 14% less held-out error at two budgets.

The practical message: **repeat an evaluator to make it steady, but check it against people before trusting it.** Steadiness hid most of what was wrong.

## 1. Background

FActScore [1] made splitting text into atomic facts a standard way to score factuality, and RAGAS [2], SAFE [3] and VeriScore [4] use related designs. Scores are known to depend on the splitting method [5, 6], and very small claims can lose the context needed to check them [7].

Separately, work on evaluation noise divides variance among items, prompts, judges and reruns [8], and studies how to spend a budget across questions and repeated runs [9]. We bring the two together. We hold answers and evidence fixed, repeat splitting and checking separately, and compare them at equal cost.

The closest recent result swaps extraction and checking models separately and finds that the checker matters more [13]. It compares models, not reruns.

In a targeted search we found no study that does this for a factuality score. Repeating claim splits is not new in itself [10], and neither are nested variance or budget planning. Our [literature review](LITERATURE.md) lists checks that are still open, so we do not claim to be first.

## 2. Method

**Data.** RAGTruth++ [11] re-annotates RAGTruth [12]: 39 question-answering and 29 summary prompts, each answered by the same six models. People marked 865 unsupported spans, which touch 28% of the 2,305 sentences.

**Evaluator.** Fixed rules cut each answer into sentences. The model lists the claims in each sentence without seeing the evidence. It then reads the evidence and one claim, and answers Yes or No. A sentence passes if all its claims pass, and an answer's score is its share of passing sentences. We compared small claims, self-contained claims and whole sentences.

**Noise.** Each answer was split six times at temperature 0.7. Splitting noise is the variance of the score across splits. A check is a single token, so its noise follows exactly from the probabilities of Yes and No. We tested those against real sampled replies.

**Equal cost.** A second pass buys either a new split with new checks, or more checks of the first split. Tokens are the main cost, with evidence charged once per checking pass. Measured seconds are secondary.

**Agreement with people.** A sentence is bad if it touches a marked span. Balanced accuracy averages the share of bad sentences flagged and good ones passed.

**Safeguards.** Prompts, data, code and analyses were hashed and public before each result was seen. The primary analysis was locked before the model saw any study question, and the other two before scores were compared with labels. Intervals leave out one question at a time. In simulation they covered the truth about 94% of the time in the primary analysis. [Every failed check and amendment](AMENDMENTS.md) is recorded.

The run made 34,503 model calls in 10.3 hours, with no crashes and no missing scores.

## 3. Results

### 3.1 Split again or check again?

![Noise ratio against the cost of a split](figures/cost.png)

Checking was the noisier step, in line with [13]. Splitting caused 23% (18% to 28%) of rerun variance with small claims. Re-splitting can still win, because each new split also gets new checks.

**Cost decides.** A split cost 0.43 of a checking pass in tokens and 5.4 in time, since splitting writes text and a check writes one token. The options break even near 0.88, a figure worked out after the run. The token advantage is about 5% less standard error. We cannot say whether it passes the 10% variance margin we had set for a difference that matters.

### 3.2 Does it agree with people?

![Agreement with people by method](figures/agreement.png)

Moderately. Small claims caught 63% of bad sentences against 46% for whole sentences, at slightly lower precision (0.49 against 0.53). On a ranking measure that ignores strictness the methods were close, 0.79 against 0.77. The gain came mostly from summaries (0.067) and was unresolved for question answering (0.018, −0.008 to 0.045). That split by task is exploratory.

### 3.3 Bias or noise?

![Consistent error and rerun noise](figures/errors.png)

For the gap between two systems, consistent error made up 76% of squared error with small claims, 67% with self-contained claims and 61% with whole sentences. Re-splitting instead of re-checking cut total error by only 1.6%.

Small claims understated every gap between a GPT model and an open model, clearly so in 4 of 8 pairs. Whole sentences came closer on these gaps, but we had not planned that comparison. One pass already ordered clearly different systems correctly: 0.05 mistakes expected in 9 pairs.

### 3.4 More questions or more repeats?

We planned a design on half the questions and tested it on the other half. When a question cost five passes, the planned design had less error than spending everything on more questions: a ratio of 0.77 (0.70 to 0.85) at the smaller budget and 0.86 (0.78 to 0.95) at the larger one. Part of the first gain may be rounding, because only four or five questions were affordable. Always splitting three times did nearly as well as planning. Counting tokens, when questions were cheap the planner chose more questions until they ran out.

## 4. Why does the evaluator disagree with people?

**This section is exploratory.** In most runs the evaluator and people disagreed on 535 of 2,305 sentences: 315 false alarms and 220 misses.

**Multiplying claims is not the main cause.** Several likely claims can multiply into a failure. That explains only 25 of the 315 false alarms (8%). Usually a single claim fails on its own.

**More claims mean more chances to fail.**

| Claims in the sentence | Good sentences flagged: split, whole | Bad sentences flagged: split, whole |
| --- | --- | --- |
| About 1 | 26%, 26% | 58%, 56% |
| About 2 | 21%, 13% | 61%, 47% |
| About 3 | 26%, 11% | 65%, 39% |
| 4 or more | 33%, 8% | 71%, 38% |

Splitting a long sentence exposes real errors that a single check glosses over, and also creates claims that fail for no good reason. Scoring by the weakest claim gave nearly the same agreement (0.68). Averaging claims was worse (0.63), because one wrong detail is diluted.

**What the errors look like.** An AI model (Codex) reviewed 50 randomly chosen disagreements and 50 other random sentences, judging each before seeing the labels. For long passages it read excerpts. The author then read its review and agreed with it. **This is not an independent human review, which our plan had called for.** Read these counts as leads.

- It gave a clear judgement on 41 of the 50 disagreements, and sided with the human labels on 32.
- **Of 30 false alarms,** it blamed the splitter for 12 and the checker for 13. In one pattern, a proposed event became a scheduled one once it was split.
- **Of 20 misses,** it thought the human mark questionable in 7, and that the checker had misread the evidence in 6. In one, the checker missed a changed surname.

## 5. Limits

- **One evaluator model,** one temperature, 68 English questions, two tasks and one laptop. The time result depends on the hardware and software.
- **Labels are imperfect.** Reviewers matched each other at F1 0.78 before resolving differences, and had seen a detector's output. Some "consistent error" may be label error.
- **The bias and noise split describes these 68 questions,** not all questions.
- **Evidence was given in full,** so retrieval noise is not covered.
- **The benchmark is public,** so the model may have seen it.
- **Not done:** an independent human error review, a planned test of prompt wording, and a second evaluator model.

## 6. What to do with this

- Report rerun noise, but do not treat a stable score as a correct one.
- If you pay by the token, split again. If you wait on the clock, reuse the claims and check again.
- If you can read the checker's probability, do. At equal noise it would save about 80% of token cost.
- Use small claims to find problem sentences. Check the scores against people before using them to compare systems.

## Reproduce it

The [runbook](RUNBOOK.md) lists the commands. Analyses take seconds from the saved scores. Dataset text and model replies are not in the repository, because RAGTruth++ states no licence.

**AI assistance.** Claude wrote most of the code and drafted this report under the author's direction. Codex reviewed plans and did the error review above.

## References

1. Min et al. (2023). [FActScore](https://arxiv.org/abs/2305.14251).
2. Es et al. (2023). [RAGAS](https://arxiv.org/abs/2309.15217).
3. Wei et al. (2024). [Long-form factuality in large language models](https://arxiv.org/abs/2403.18802).
4. Song et al. (2024). [VeriScore](https://aclanthology.org/2024.findings-emnlp.552/).
5. Wanner et al. (2024). [A Closer Look at Claim Decomposition](https://arxiv.org/abs/2403.11903).
6. Hu et al. (2025). [Decomposition Dilemmas](https://arxiv.org/abs/2411.02400).
7. Gunjal and Durrett (2024). [Molecular Facts](https://arxiv.org/abs/2406.20079).
8. Messing (2026). [Hidden Measurement Error in LLM Pipelines](https://arxiv.org/abs/2604.11581).
9. Ning et al. (2026). [Agentic RAG Evaluation](https://arxiv.org/abs/2610.05034).
10. Yen (2026). [Decomposition-Induced Context-Memory Conflict](https://arxiv.org/abs/2608.10627).
11. Kümmel (2025). [RAGTruth++](https://www.blueguardrails.com/en/blog/ragtruth-plus-plus-enhanced-hallucination-detection-benchmark).
12. Niu et al. (2023). [RAGTruth](https://arxiv.org/abs/2401.00396).
13. Wang et al. (2026). [ElementCheck](https://arxiv.org/abs/2608.26118).
