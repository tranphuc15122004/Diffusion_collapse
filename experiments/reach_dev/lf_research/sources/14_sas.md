# Source 14 · Theoretical order optimization

- **Exact title:** [Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models](https://proceedings.mlr.press/v306/xu26ah.html)
- **Authors / date:** Jiawei Xu, Minghui Liu, Aakriti Agrawal, Yifan Chen, Furong Huang; ICML 2026, PMLR 306, pp. 141420–141449.
- **Type:** Peer-reviewed primary theory-and-method paper, published in Proceedings of the 43rd International Conference on Machine Learning.
- **Credibility:** 5/5 for the stated mismatch bound and evaluated SAS method: the proceedings record is primary and the paper presents a derivation and experiments. Generalization beyond its tasks/models still requires evidence.
- **Recency:** 5/5.
- **Bias:** 3/5. The authors introduce SAS and report its performance; the theorem bounds sequential decoding mismatch, not semantic answer-group coverage.

## Relevance to order and mathematical claims

SAS derives an upper bound on sequential decoding mismatch using pathwise log-likelihood and turns the bound into a reward for an unmasking order. It then learns an order policy with GRPO while keeping the denoiser frozen. This establishes that order itself is a principled optimization target and that theory can be attached to a specific trajectory-level discrepancy.

This is useful as a standard for mathematical scope: state exactly which divergence or risk the proof controls. A bound on sequential likelihood mismatch does not, without an additional argument, imply higher accuracy, recall, or equal-hit.

## Limits for the current project

SAS is a learned policy, not a training-free signal gate. Its reported endpoints are puzzle accuracy and pass@1 on math/code, not multi-sample answer-group equal-hit. The theorem's target differs from the project's semantic-coverage target; it is methodological precedent, not evidence that the equal-hit question is already solved.

## Short verified quote (10 words)

> “derive a tractable upper bound on the sequential decoding mismatch”
