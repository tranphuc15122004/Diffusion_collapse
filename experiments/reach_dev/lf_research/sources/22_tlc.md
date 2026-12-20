# Source 22 · Two temperatures for dLLM sampling

- Title: [A Tale of Two Temperatures: Simple, Efficient, and Diverse Sampling from Diffusion Language Models](https://arxiv.org/abs/2604.09921)
- Authors: Theo X. Olausson, Metod Jazbec, Xi Wang, Armando Solar-Lezama, Christian A. Naesseth, Stephan Mandt, Eric Nalisnick.
- Date/version: 10 Apr 2026, revised 10 Aug 2026, arXiv v2.
- Type: Primary theoretical and empirical preprint.
- Credibility: 4/5. It defines the sampler, supplies an idealized fork-token model, formal statements, experiments, and code.
- Recency: 5/5 for dLLM sampling.
- Bias: 3/5. Authors propose TLC/TCT and conduct the comparisons. Their limitations section says there is no principled way to tune position temperature optimally and sensitivity is not comprehensively tested.

## Findings relevant here

The paper separates token temperature from position temperature. Token temperature changes which token is sampled at a position. Position temperature randomizes the order in which positions are committed. TLC and TCT are tempered versions of low-confidence and confidence-threshold remasking.

An idealized anchor-fork model links remasking order to entropy at a position that changes semantic outcomes. It predicts that confidence-ranked orders can reveal confident anchor tokens before a branching token, reducing uncertainty at that branching point. TLC reports improved Pass@k coverage while retaining parallel decoding.

This matters because the project's TLC10 comparison is already a stochastic-order baseline. A method that merely adds noise to position choice or delays a confidence-based schedule is weakly differentiated. The paper studies solution-level coverage and fork entropy. It does not provide a correctness-conditioned semantic equal-hit objective.

## Scope limits

The paper focuses on Pass@k for math and code rather than recall over multiple gold factual-answer groups. It explicitly says that it lacks a mechanism to choose an optimal position temperature and does not comprehensively test parameter sensitivity. Its TLC method should not be equated automatically with the project's TLC10 row.

The project lock states that TLC10 is a repo variant and recommends a separate faithful reproduction before making claims about the original method.

## Short verified quote

> “T_token governs the entropy of what token is predicted at each position”
