# Source 13 · Confidence-anchored adaptive order

- **Exact title:** [Cord: Confidence-Anchored Order Residual Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2610.39372)
- **Authors / date:** Chengwei Zhou, Zhaoyan Jia, Massoud Pedram, Gourav Datta; arXiv v1 submitted 29 Oct 2026.
- **Type:** Primary method and empirical preprint. No public implementation link was verified in the sources checked.
- **Credibility:** 4/5 for its reported method and experiments: it provides an explicit reveal-score construction, sequence-level reward objective, ablations, and evaluations across three dLLMs and five benchmarks. Independent replication was not located.
- **Recency:** 5/5.
- **Bias:** 3/5. The authors train CORD and report its gains; its verifier-based task-success objective is not an equal-hit objective.

## Direct relevance

CORD keeps confidence decoding as an anchor, then adds prompt- and state-conditioned residuals for generation direction, proximity to revealed context, and two-sided infilling. A small coefficient policy is trained from sequence-level reward, and one coefficient program determines a full state-dependent reveal trajectory. This is prior art for learning when and how to depart from confidence-based position order.

CORD is not the same as a training-free temporal-stability gate. Its relevance is that adaptive confidence-anchored reveal order and task-conditioned deviations are already active research directions; a claim at that level needs a narrower objective or mechanism.

## Limits for the current project

CORD evaluates verifier-defined task success on math, code, and Sudoku, with single-rollout task scores. It does not report equal-hit over multiple correct semantic answer groups. Its learned policy requires training rollouts and verifiers, unlike a lightweight inference-only rule. Its results therefore do not establish that any confidence residual improves diversity or that the project is redundant in its exact endpoint.

## Short verified quote (8 words)

> “not how useful revealing that position will be”
