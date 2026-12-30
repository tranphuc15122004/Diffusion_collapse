# ACL 2027 Theme Track — Mock Peer Review

**Paper:** *Too Late to Branch: Why Diffusion Language Models Lose Alternative Answers*

**Track:** Homogenization and Knowledge Collapse in LLMs

**Recommendation: 3.5/5 — Borderline Conference, leaning toward acceptance.**

I reviewed all 25 pages, including the supplementary experiments, mathematical derivations, and ablations. I also checked the closest related work and evaluated the paper using the official ARR scoring criteria. [ACL Rolling Review](https://aclrollingreview.org/reviewform?utm_source=chatgpt.com)

:chatgpt-content-reference{index="4"}[ACL2027_Theme_Track_Review.pdf](sandbox:/workspace/scratch/4245d7cc0f10/output/pdf/ACL2027_Theme_Track_Review.pdf)

## 1. Reviewer scores

| Criterion | Score | Assessment |
|---|---:|---|
| Soundness | 3.5/5 | Good, with methodological concerns |
| Excitement | 4/5 | Exciting |
| Overall assessment | **3.5/5** | **Borderline Conference** |
| Reproducibility | 3/5 | Some difficulty reproducing |
| Reviewer confidence | 4/5 | Quite confident |
| Theme relevance | 5/5 | Excellent |
| Ethical concerns | None significant | No additional review needed |

Theme relevance is my supplementary assessment.

## 2. Summary

The paper investigates why masked diffusion language models repeatedly generate a small subset of valid answers despite having access to substantially more alternatives.

The authors identify three factors governing answer collapse:

- **Where:** The position at which valid answers diverge.
- **When:** The timing of sampling and revealing that position.
- **Which:** The ability to distinguish valid completed answers through self-verification.

These findings motivate TWIG, a decoding algorithm combining prefix-tree exploration, self-verification, and independent sampling.

The paper evaluates its hypotheses through controlled interventions, multiple diffusion checkpoints, eight baseline decoders, and several QA and open-ended generation benchmarks.

## 3. Summary of strengths

### S1. Excellent alignment with the ACL 2027 theme

This is among the strongest aspects of the submission. The official theme explicitly welcomes research on decoding-induced homogenization, measurement frameworks, exploration of possible responses, and mitigation strategies. The paper addresses all four directly. [ACL 2027](https://2027.aclweb.org/calls/main/?utm_source=chatgpt.com)

The distinction between accuracy and diversity among correct answers is particularly valuable.

### S2. Strong mechanistic investigation

The strongest contribution is Section 3.3, especially the intervention separating sampling time from visibility.

The four-way replay experiment provides an insightful account of how alternative answers disappear during generation. I find the following result particularly compelling:

| Intervention | LLaDA matched coverage | Dream matched coverage |
|---|---:|---:|
| Hide an early opening | −0.11 | −0.14 |
| Draw the opening late but reveal it | −0.19 | −0.18 |

The second intervention reduces diversity even while improving accuracy. This directly demonstrates why accuracy-based evaluation can conceal answer homogenization.

### S3. Meaningful contribution beyond existing work

Prior research has already established several related mechanisms.

| Prior work | Established finding |
|---|---|
| Ni et al. (2026) | Arbitrary ordering can bypass uncertain decisions |
| Olausson et al. (2026) | Confidence-based remasking can reduce fork-token entropy |
| Jeon et al. (2026) | Low-confidence remasking suppresses unlikely sampled tokens | :chatgpt-content-reference{index="2"}


The present paper advances this literature through the **moving branch-point experiment, separation of sampling and visibility, and measurement of distinct correct alternatives**.

I consider these contributions sufficiently novel for ACL.

### S4. Extensive experimental analysis

The experimental coverage is unusually comprehensive.

- Six diffusion checkpoints and additional autoregressive comparisons.
- Eight main baseline decoders.
- Twenty-two additional baseline configurations.
- Paired bootstrap confidence intervals and Holm correction.
- Multiple ablations of tree construction, verification, and sampling.
- Runtime and inference-cost comparisons.

I particularly appreciate the authors' willingness to report unfavorable results against EGI and the limitations of TWIG on longer responses.

## 4. Summary of weaknesses

### W1. Matched coverage may depend on shared randomness

**Severity: Major — my primary methodological concern.**

Equation (9) correctly implements rarefaction. However, the choice

\[
m=\min(N_A,N_B)
\]

deserves additional scrutiny when the two experimental conditions share random numbers.

The smaller correct count can contain information about which answers were generated. Consequently, two decoders with identical marginal answer distributions can produce a nonzero expected matched difference under certain couplings.

I constructed and numerically verified the following counterexample.

| Decoder A | Decoder B | Probability |
|---|---|---:|
| X | X | 0.10 |
| X | Y | 0.10 |
| Y | Incorrect | 0.10 |
| Incorrect | X | 0.10 |
| Incorrect | Incorrect | 0.60 |

Both decoders have identical accuracy and identical conditional answer distributions.

Nevertheless, exhaustive enumeration of all \(5^8\) paired outcomes gives

\[
\mathbb{E}[\Delta_{\text{matched}}]
=-0.05420816.
\]

This demonstrates a potential sensitivity of the estimator. It does not establish that the reported experimental effects are artifacts.

**Requested revision:** Recompute the Section 3 matched comparisons using independently paired seeds while preserving the same questions and passage order. Report sensitivity to fixed matched counts, particularly \(m=2\).

The main decoder comparisons already average across seed pairs, which partially addresses this concern.

### W2. The incremental contribution of TWIG remains insufficiently isolated

**Severity: Major.**

The paper acknowledges that Prefix uses \(T=0.6\), whereas TWIG constructs its tree at \(T=1\).

This is an important confound because Prefix alone recovers a considerable fraction of the improvement.

| CoverageQA | LLaDA | Dream |
|---|---:|---:|
| Det | 1.06 | 0.99 |
| Prefix | 1.44 | 1.61 |
| TWIG | 1.80 | 2.04 |
| Gain recovered by Prefix | 52% | 59% |

A temperature-matched Prefix baseline is necessary to establish how much improvement genuinely comes from tree exploration.

I would request the following configurations.

- Prefix at \(T=1\), top-p 0.95.
- Prefix with the same self-verification procedure.
- TWIG restricted to finished leaves without verification.
- Full TWIG.

Report accuracy, raw coverage, matched coverage, and computational cost together.

### W3. The self-verification component has limited evidence of improving diversity

**Severity: Moderate.**

Table A21 contains one of the most important findings in the entire paper.

| Dataset | Model | Finished leaves by likelihood | TWIG |
|---|---|---:|---:|
| QAMPARI | LLaDA | **0.257** | 0.238 |
| QAMPARI | Dream | 0.327 | **0.332** |
| CoverageQA | LLaDA | **1.935** | 1.802 |
| CoverageQA | Dream | **2.165** | 2.042 |

The finished-only values are expectations, while TWIG values are measured.

On CoverageQA, verification improves accuracy but concentrates probability on fewer valid answers. On QAMPARI, the authors find no reliable ranking benefit.

This is scientifically interesting and deserves greater prominence in the main paper. For the theme track, the finding that **self-verification can itself induce homogenization** could become a significant contribution.

### W4. Limited evidence of practically meaningful diversity on closed-book QAMPARI

**Severity: Moderate.**

The relative improvements are impressive, but absolute coverage remains low.

For a batch containing \(D\) distinct correct answers,

\[
P(D\geq2)\leq \mathbb{E}[D]-P(D\geq1).
\]

Using Table 2, we obtain the following upper bounds.

| Model | TWIG #Ans | Pass@8 | Maximum possible fraction with ≥2 correct alternatives |
|---|---:|---:|---:|
| LLaDA | 0.238 | 17.44% | 6.36% |
| Dream | 0.332 | 24.50% | 8.70% |

These are upper bounds calculated from rounded reported means.

Consequently, fewer than approximately 9% of closed-book QAMPARI batches can demonstrate multiple distinct correct answers.

The authors appropriately acknowledge the first-hit contribution. Nevertheless, I would emphasize CoverageQA and passage-conditioned QAMPARI as the primary evidence for the proposed collapse mechanism.

### W5. Generalization beyond short factual answers remains uncertain

**Severity: Moderate.**

The Infinity-Chat evaluation uses only 50 prompts, with automatic embedding-based diversity and heuristic usability filters.

On Dream, TWIG provides no statistically reliable SVP improvement over EGI. It also fails to establish a reliable advantage over its own Prefix continuation.

Furthermore, Appendix E reports substantial differences between higher- and lower-overlap CoverageQA questions.

| Matched improvement over Det | Higher overlap | Lower overlap |
|---|---:|---:|
| LLaDA | +0.78 | +0.12 |
| Dream | +0.86 | +0.21 |

The effect remains positive in both groups, but the magnitude is highly dependent on question composition.

A breakdown excluding country-related questions would help clarify generality.

## 5. Questions for the authors

1. **Does the matched coverage advantage survive independent seed pairing in the timing experiments?**

2. How much of TWIG's improvement remains against Prefix at \(T=1\) with equivalent truncation?

3. Why should self-verification be included in the default decoder when the finished-only distribution achieves comparable or greater coverage?

4. Can the authors report the interaction between sampling time and visibility using a common matched count across all four replay conditions?

5. What percentage of QAMPARI batches actually contain at least two distinct correct answers?

6. Can the authors release the evaluation IDs, pilot exclusions, question pairings, and scoring implementation?

## 6. Minor comments

- Proposition 1 is mathematically straightforward and applies to an idealized sampling procedure that differs from implemented TWIG. Some of this material could move to the appendix.
- Section 2 should discuss Olausson et al.'s formal analysis of fork tokens more explicitly.
- Table A21 deserves placement in the main paper.
- Figure 2 is informative but somewhat crowded.
- The title is memorable and appropriate.
- The writing is generally clear, concise, and considerably better than the average submission I encounter in this research area.

## 7. Overall assessment

I lean toward accepting this paper at the main conference because the mechanistic investigation provides valuable insight into decoding-induced homogenization. The experiments distinguishing the location and timing of branching decisions are especially relevant to the theme track.

My principal reservations concern the statistical interpretation of matched coverage and the attribution of TWIG's improvements to its individual components.

**I would be comfortable recommending Findings in its current form and would consider raising my score to 4.0 — Conference if the two primary methodological concerns are resolved.**

---

## My recommendation to you as the author

I would keep this submission in the **ACL 2027 Theme Track**.

If revision time is limited, prioritize these changes in order.

| Priority | Revision | Expected impact |
|---|---|---|
| 1 | Independent-seed sensitivity analysis for matched coverage | Very high |
| 2 | Add Prefix at \(T=1\) | Very high |
| 3 | Promote Table A21 into the main paper | High |
| 4 | Report the full sampling-time × visibility interaction | High |
| 5 | Report the probability of obtaining two or more distinct correct answers | High |
| 6 | Add non-country CoverageQA analysis | Medium |

The strongest positioning for this paper is **a mechanistic study of answer homogenization in diffusion language models, with TWIG as an experimentally motivated mitigation**.

That contribution is more compelling than a claim of general superiority in diverse decoding. The paper already contains substantial evidence supporting this positioning.

*This assessment is based on the supplied manuscript, independent numerical checks, and related literature. I did not reproduce the model inference experiments or inspect the authors' implementation.*