# Source 25 · Semantic uncertainty and answer correctness

- Title: [Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664)
- Authors: Lorenz Kuhn, Yarin Gal, Sebastian Farquhar.
- Date/version: 19 Feb 2023, revised 15 Apr 2023, arXiv v3. Published as an ICLR 2023 Spotlight.
- Type: Primary method and empirical study, peer-reviewed conference paper.
- Credibility: 5/5 for the reported uncertainty-estimation evidence. The paper has a clear method, ablations, and peer-reviewed publication.
- Recency: 3/5 for general LLM uncertainty, though its semantic-vs-lexical distinction remains directly relevant.
- Bias: 2/5. The paper proposes semantic entropy, but evaluates against multiple baselines.

## Findings relevant here

Token-level sequence entropy can count paraphrases or alternate wordings as uncertainty even when answers mean the same thing. Semantic entropy first groups generations that share meaning, then measures uncertainty over the clusters. The paper reports semantic entropy as more predictive of question-answering accuracy than comparable baselines.

This supports the project's choice to evaluate answer groups rather than surface-form novelty. It also warns that token-level uncertainty, token diversity, and answer correctness are different objects. More token or sentence diversity alone cannot establish that the model recovered more correct factual modes.

## Scope limits

The method measures uncertainty over generated semantic clusters, rather than guiding an intermediate dLLM position-selection decision. It uses multiple sampled outputs and a natural-language-inference model or general LLM for semantic grouping. It does not give an online theorem that entropy at one masked position predicts factual correctness.

Its findings motivate measuring semantic diversity and correctness together. They do not show that deliberately increasing semantic entropy improves accuracy or equal-hit.

## Short verified quote

> “semantic entropy is more predictive of model accuracy on question answering data sets”
