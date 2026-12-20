# Source 23 · Stability-weighted decoding

- Title: [Stability-Weighted Decoding for Diffusion Language Models](https://arxiv.org/abs/2604.17068)
- Authors: Yue Wu and Jian Huang.
- Date/version: 18 Apr 2026, arXiv v1.
- Type: Primary theoretical and empirical preprint.
- Credibility: 4/5 for what it tests and formalizes. It provides an explicit theorem, algorithm, and evaluations on LLaDA-8B and Dream-7B.
- Recency: 5/5.
- Bias: 3/5. The same authors propose SWD and report its advantages. Results on standard correctness benchmarks do not independently establish semantic diversity or factual mode recovery.

## Direct overlap with a stability proposal

SWD computes temporal instability as KL divergence between the predictive token distributions at consecutive denoising steps. It reduces each position's selection score by an exponential factor in that KL. Thus the general idea “compare token distributions at the same position across steps, and gate when they have stabilized” is already proposed in a dLLM decoding paper.

The paper derives, in expectation over a context update sampled from the reverse process, equality between expected consecutive-step KL and conditional mutual information. It then lower-bounds information between a token and the total masked context by that expected instability. This supports a dependency signal under its probabilistic setup. It does not prove that a stable token is factually correct, that stable positions will increase answer-group equal-hit, or that a schedule satisfies an accuracy non-inferiority bound.

SWD is a close implementation-level baseline for the next method idea. A new claim needs a task-specific component beyond inter-step KL stability, such as an explicit lexical opportunity and a correctness-risk budget, with proofs scoped to those quantities.

## Scope limits

Experiments target HumanEval, MBPP, GSM8K, and MATH500 with accelerated parallel decoding. Reported endpoints are single-answer accuracy and NFE. The paper does not measure multiple-sample CoverageQA equal-hit. Its generalized parallel-decoding argument also makes a conditional-independence approximation for positions selected together, described in its preliminaries.

The theorem is an information dependency result, not a theorem about semantic truth. A larger inter-step KL is evidence that new context changes a token's distribution under the model, not evidence that a particular candidate is wrong.

## Short verified quote

> “temporal instability, quantified by the KL divergence between consecutive prediction distributions”
