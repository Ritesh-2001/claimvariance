# Literature review

Targeted design review, 28 December 2026. We screened abstracts, selected full-text sections, methods and relevant supplementary material. Depth varies by source. This is a design synthesis, not a systematic review or an exhaustive citation census.

## The short version

| Topic | State of the field | Room left for this project |
| --- | --- | --- |
| Splitting evaluation noise into sources | Well developed | Splitting claims has not appeared as a source in what we found |
| Spending an evaluation budget | Crowded | Testing the choice between re-splitting and re-checking |
| Effect of the splitting method on scores | Well established | Variation between reruns of the *same* method |
| Best claim size | Active and unsettled | Noise and accuracy measured together |

## 1. Noise in LLM evaluation

- **Messing (2026), [Hidden Measurement Error in LLM Pipelines](https://arxiv.org/abs/2604.11581), accepted at NeurIPS 2026.** Introduces Total Evaluation Error, which divides variance among items, prompt variants, judges, temperature and replications, then projects the error of other designs. In its safety example the choice of judge accounts for 43.8% of variance. **This is the closest framework.** Its model has no claim-splitting stage. Its MMLU example already shows that once all items are used, averaging over prompts keeps reducing error, so that general point is not ours.
- **Miller (2024), [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640).** Treats questions as a sample from a larger population and gives formulas for comparing two models and planning sample size.
- **Zhu et al. (2026), [CyclicJudge](https://arxiv.org/abs/2603.01865).** Divides benchmark variance into scenario, generation, judge and residual parts, and rotates judges to reduce bias.
- **Shao (2026), [Beyond Query Resampling](https://arxiv.org/abs/2612.07802).** Shows that intervals which resample only queries can be too narrow when judges also vary.

## 2. Spending a limited budget

- **Ning et al. (2026), [Agentic RAG Evaluation](https://arxiv.org/abs/2610.05034).** Compares questions, search trajectories and repeated answers in a nested design. At matched token cost, more questions cut standard error by 33% against five reads. **This is the closest design.** Our split and check stages play the role of its trajectories and reads, but inside the evaluator rather than the system being tested.
- **Saha et al. (2026), [LLM-as-Judge on a Budget](https://arxiv.org/abs/2602.15481).** Sends more judge calls to answers whose scores vary most. It repeats one judging step and has no splitting stage.
- **Lee et al. (2026), [Instance-Optimal Estimation with Multiple LLM Judges](https://arxiv.org/abs/2605.23362).** Extends the problem to judges with different prices and reliability. The human comparison checks for discrepancies. Finite-sample agreement cannot establish unbiasedness.

An adaptive allocation algorithm would enter a busy area, so it is out of scope.

## 3. Splitting answers into claims

- **Min et al. (2023), [FActScore](https://arxiv.org/abs/2305.14251).** The standard method: split text into atomic facts and report the share supported by a source.
- **Wanner et al. (2024), [A Closer Look at Claim Decomposition](https://arxiv.org/abs/2403.11903).** Shows FActScore is sensitive to the splitting method and notes that the metric blames the tested model for errors made while splitting. **This is the closest argument on the splitting side**, but it compares methods, not reruns.
- **Hu et al. (2025), [Decomposition Dilemmas](https://arxiv.org/abs/2411.02400).** Finds a trade-off between the accuracy splitting adds and the noise it introduces, and names error types such as lost context and over-splitting. Its model calls use temperature 0.
- **Huang (2025), [DecMetrics](https://arxiv.org/abs/2509.04483).** Scores a set of claims for completeness, correctness and redundancy. Its "semantic entropy" measures overlap within one set, not change between runs.
- **Wan et al. (2025), [FaStfact](https://arxiv.org/abs/2510.12839).** Compares extraction and verification with human annotations separately. It looks at error by stage, where we look at variance by stage.
- **Huang et al. (2025), [MedScore](https://arxiv.org/abs/2505.18452)** and **Munnangi et al. (2024), [FactEHR](https://arxiv.org/abs/2412.12422).** Both report large differences between splitting methods or models on medical text.

## 4. How big should a claim be?

- **Gunjal and Durrett (2024), [Molecular Facts](https://arxiv.org/abs/2406.20079).** Argues that very small claims can lose the context needed to check them. Proposes claims that stand alone while adding as little as possible. This motivates our second claim size.
- **Wanner et al. (2024), [DnDScore](https://arxiv.org/abs/2412.13175).** Studies splitting and adding context together.
- **Liu et al. (2026), [TriQua](https://arxiv.org/abs/2608.05228).** Stores simple claims as triples and attaches qualifiers to complex ones.

## 5. Human-labelled data

- **Niu et al. (2023), [RAGTruth](https://arxiv.org/abs/2401.00396).** Nearly 18,000 answers from six models with hallucinated spans marked. Released under the MIT License.
- **Kümmel (2025), [RAGTruth++](https://www.blueguardrails.com/en/blog/ragtruth-plus-plus-enhanced-hallucination-detection-benchmark).** Re-annotates 408 RAGTruth answers and raises the marked spans **from 86 to 865**. Two people reviewed every answer, agreeing at F1 0.78 before resolving differences.
- **Yu et al. (2026), [RT4CHART](https://arxiv.org/abs/2603.27752).** Re-annotates the wider test split and finds 1.68 times as many hallucination cases.

**This changed our plan.** The original RAGTruth labels miss too much to serve as the accuracy reference. We use RAGTruth++ instead. Its reviewers saw the output of an automatic detector first, which may have influenced them.

## 6. Closest methods and implications

[Sun, Apley and Staum](https://doi.org/10.1287/opre.1110.0932) treat the variance of a conditional expectation in nested simulation. This gives a statistical precedent for correcting between-split variance for finite checks. When the full conditional mean of a binary verdict is accessible, its sampling variation can instead be integrated out. A new estimator is unnecessary.

[Messing's supplement](https://solomonmg.github.io/pdf/totalevalerror_si.pdf) explicitly includes design projections and budget optimization. A planner alone would reproduce established work. [Ning et al., methods and appendix](https://arxiv.org/html/2610.05034v1) analyze paired policy differences and account for dataset effects. Their token comparisons and fee uncertainty motivate using a common price model, reporting domain effects and separating estimated from actual cost. We vary the measurement stage on saved answers. System generations remain fixed.

[Chen et al.](https://arxiv.org/abs/2601.05420) study inference with noisy automatic labels and validation data. This highlights a boundary of our approach. More repeats do not identify a systematic bias. We use the study labels only to measure error and do not fit a bias correction from them.

[Claimify](https://aclanthology.org/2025.acl-long.348/) evaluates extraction coverage and context preservation. [Lu et al.](https://aclanthology.org/2025.acl-long.254/) optimize decomposition for downstream verification. Together they motivate measuring omissions and retaining an intact sentence control. [Akhter et al.](https://arxiv.org/abs/2602.10380) show that evidence alignment matters. Providing the same passage to every checker controls retrieval variation while potentially disadvantaging small claims. A null result would be conditional on that setup.

[RAGAS](https://arxiv.org/abs/2309.15217) supplies a practical statement-based faithfulness setting. [VeriScore](https://aclanthology.org/2024.findings-emnlp.552/) distinguishes verifiable statements from other text. [SAFE](https://arxiv.org/abs/2403.18802) adds search to long-form fact checking. A rerun of a search pipeline can change evidence as well as claims. We hold evidence fixed, record explicit non-factual decisions and measure within-method variation separately from switching methods.

## Comparison matrix

Entries describe the design relevant to this study. A dash means the reviewed material did not establish that feature. It does not prove absence in every experiment or later version.

| Study | Repeated extraction | Repeated judgment | Variance target | Allocation | Human reference or quality check |
|---|---|---|---|---|---|
| Messing | — | Yes | Multiple measurement facets | Design projections | Task dependent |
| Ning et al. | Search trajectories | Reader answers | Paired policy differences | Token budgets | QA references |
| Saha et al. | — | Yes | Judge variability | Adaptive per item | — |
| Wanner and Hu studies | Method comparisons | — | Decomposition effects | — | Verification performance |
| Claimify | Extraction quality | — | Coverage and context | — | Extraction evaluation |
| Lu et al. | Alternative decompositions | — | Downstream verification | Decomposition policy | Verification labels |
| VeriScore and SAFE | Extraction pipelines | — | End-to-end factuality | — | Human comparisons |
| ClaimVariance, proposed | Independent seeds | Exact verdict probabilities | Splitting and checking noise in paired gaps | Re-split or re-check at equal cost | Sentence labels and system gaps |

## Second check, 28 December 2026

We searched again for studies that rerun claim splitting, and searched the text of the closest candidates for repeated runs and variance.

- **[Yen (2026)](https://arxiv.org/abs/2608.10627) regenerates every claim split five times** at temperature 0.7. It uses this to check the stability of a probe on model activations. It does not measure the variance of a factuality score or compare splitting with checking. So repeating the splits is not new in itself.
- **Messing's supplement** lists an "extraction method" variance term. The supplement describes extraction as reading the score out of a model's reply, not as extracting claims. The term is listed as a fixed design choice.
- **[Amatya et al. (2026)](https://arxiv.org/abs/2610.18415)** test the reproducibility of methods that aim to improve factuality. They show that VeriScore can count non-claims and repeated claims as supported.
- **[Gupta et al. (2026)](https://arxiv.org/abs/2611.31266)** argue for repeated runs of a deployed RAG system. They study variation in the system, not in a claim-based evaluator.

We found no study that separates splitting noise from checking noise in a factuality score. This was a text search, not a full reading of each paper.

## Third check, 29 December 2026

We followed citations through Semantic Scholar and filtered titles and abstracts for words about repeated runs, variance, reliability and claims. It listed 63 papers citing Wanner et al. (2024), 58 citing Hu et al. (2025), 21 citing Messing (2026) and 1 citing Ning et al. (2026). We then searched the text of the closest ones.

- **[Wang et al. (2026), ElementCheck](https://arxiv.org/abs/2608.26118)** swaps the extraction model and the checking model separately. Performance changes less across extractors than across checkers. **This is the closest new result**, and it fits our finding that checking is the noisier step. It compares different models, where we rerun one model, and it does not compare costs.
- **[Wan et al. (2025), FaStfact](https://arxiv.org/abs/2510.12839)** reports a "variance" for both extraction and verification. The paper defines it as the absolute gap from human annotations, not change between reruns.
- **[Srinivasan (2026)](https://arxiv.org/abs/2608.11323)** divides variance to size agent evaluations. It has no claim-splitting stage.
- **Claimify:** two further searches found no study of how much its extraction changes between runs.

The conclusion is unchanged. We found no study that separates splitting noise from checking noise in a factuality score and compares them at equal cost. The filter used abstracts, so a paper that mentions this only in its body could be missed. The citation lists for Claimify and for later versions of these papers were not available.

## Search record and conclusion

Searches combined claim decomposition, variance, repeatability, factuality, repeated runs, judge bias and budget allocation. We searched ACL Anthology and OpenReview directly, including [the Hu submission](https://openreview.net/pdf?id=wT6R0z9kbx) and [the Lu submission](https://openreview.net/pdf?id=pzFpmSVjQE). We searched titles of Wanner, Hu and Messing alongside follow-on work and screened RAGAS, VeriScore and SAFE for rerun studies. We counted conference and preprint versions together. Product issue reports can motivate a test but provide no controlled estimate.

The closest overlap is nested budget allocation. The narrower study still worth doing holds the answers and evidence fixed, repeats splitting and checking separately, and compares their value at equal cost. We did not find one, but have not shown that none exists. If a closer study appears, use it as a replication target.

## Still to check

- [ ] Author to read Messing (2026), its supplement, and Ning et al. (2026) in full
- [x] Follow papers that cite Wanner et al. (2024), Hu et al. (2025), Messing (2026) and Ning et al. (2026) in a citation index
- [x] Look for repeatability studies of RAGAS, VeriScore and SAFE. None found
- [x] Do the same for Claimify. None found
- [ ] Confirm the comparison matrix against each paper, especially the dashes
- [ ] Open the two OpenReview links above. They refused an automated check twice. Both papers are cited from their published versions
- [x] Repeat the search and confirm paper versions. On 29 December 2026 the latest were Messing v8, Ning v1, Saha v2, Hu v2 and Wanner v1

Full citations are in [references.bib](references.bib).
