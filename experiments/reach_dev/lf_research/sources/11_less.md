# Source 11 · LESS mutual-stability sampling

- **Exact title:** [LESS Is More: Mutual-Stability Sampling for Diffusion Language Models](https://arxiv.org/abs/2606.16908)
- **Authors / date:** Amr Mohamed, Guokan Shang, Michalis Vazirgiannis; arXiv v1 submitted 15 Jun 2026.
- **Type:** Primary methods paper and empirical preprint; code is available at [amr-mohamedd/LESS-Is-More](https://github.com/amr-mohamedd/LESS-Is-More).
- **Credibility:** 4/5 for the specified sampler and reported experiments: it defines the rule, gives ablations, and evaluates three dLLM families on seven benchmarks. It remains a preprint without independent replication located in this search.
- **Recency:** 5/5 for the 2026 dLLM-decoding literature.
- **Bias:** 3/5. The authors propose LESS and tune thresholds; their objective is accuracy–compute trade-off, not semantic answer-group coverage.

## Direct relevance

LESS treats each position's commitment as an online stopping decision. A position becomes eligible only if all three tests pass: current top-1 confidence is high; the top-1 token persists across recent reverse steps; and the predictive distribution has low inter-step Jensen–Shannon divergence (JSD), computed after retaining top-K candidates and pooling the remaining vocabulary mass. It then selects eligible positions using a frontier-first policy, with a forced-progress fallback.

This is a close, explicit prior art for combining confidence with temporal stability to control when positions are unmasked. It is closer to a confidence-plus-stability gate than a method using only token-ID agreement or only inter-step KL. Any novelty claim for that combination would be untenable.

## Limits for the current project

LESS targets accuracy and inference cost across general knowledge, math, and code benchmarks. It does not report CoverageQA-style equal-hit over correct gold-answer groups, nor a recall-versus-equal-hit trade-off. Its stability thresholds regulate local token commitment; they do not establish that an answer is correct or that the next output will occupy a new correct semantic group. The paper itself describes a quality–efficiency trade-off controlled by confidence and JSD thresholds.

## Short verified quote (9 words)

> “top-1 prediction has high confidence, its top-1 token persists”
