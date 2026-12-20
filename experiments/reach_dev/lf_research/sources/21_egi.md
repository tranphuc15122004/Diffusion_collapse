# Source 21 · EGI on masked diffusion language models

- Title: [Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs](https://arxiv.org/abs/2609.34509)
- Authors: Moongyu Jeon, Dongjae Jeon, Bumjun Kim, Mingyu Kim, Albert No.
- Date/version: 28 Sep 2026, arXiv v1.
- Type: Primary empirical/theoretical preprint.
- Credibility: 4/5 for the reported experiments and derivations, as the authors specify datasets, budgets, samplers, and metrics.
- Recency: 5/5 for dLLM decoding methods.
- Bias: 3/5. The authors introduce EGI and evaluate it. Treat superiority claims as those in this paper, not as independent replication.

## Findings relevant here

The paper separates two often-confounded samplers. LCR samples proposals at all masked positions and commits only a sampled proposal with high model probability. TPP selects a position first, then samples from its token distribution. In their analysis and LLaDA experiments, proposal rejection under LCR suppresses non-top token commitments, while TPP avoids much of that effect.

EGI makes a one-step ordering intervention. It chooses the currently highest-entropy position for the first sampled token, then follows TPP. The paper reports gains in rollout diversity and solution coverage over TPP and autoregressive rollouts on GSM8K and HumanEval, including Pass@k and Potential@k.

This is direct prior art for using early entropy to open alternative dLLM paths. EGI’s contribution is already about rollout diversity and coverage, so the project’s claim must be framed around the additional target it measures and controls, such as correctness-conditioned equal-hit among answers.

## Scope limits

The reported tasks are math and code generation, where unit-test correctness and Pass@k are available. They do not evaluate answer-group equal-hit on CoverageQA or whether more accurate answers spread across gold semantic categories. The evaluation also distinguishes lexical diversity from solution coverage. These quantities should not be conflated.

The locked project protocol calls its EGI and TLC10 entries repo implementations, not faithful replications of the paper methods. This is explicitly noted in [the Phase II lock](../../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md).

## Short verified quote

> “Entropy-Guided Initialization (EGI), which samples the first token at the highest-entropy position”
