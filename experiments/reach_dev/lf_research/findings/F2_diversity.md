# F2 · Denoising order, semantic diversity, and factual correctness

## Question

What does prior work establish about dLLM rollout diversity, and what does it leave open for the project's CoverageQA equal-hit goal?

## Findings

### 1. EGI and TLC already spend ordering flexibility to increase solution coverage

EGI chooses the highest-entropy position at the first step, then uses TPP. Its reported outcomes include lexical diversity, Potential@k, and Pass@k on GSM8K and HumanEval. TLC/TCT temper position-selection rules and connect order to fork-token entropy. Both are direct prior work on sampler order and multiple-rollout coverage. The project's EGI/TLC10 rows are repo variants per the locked Phase II protocol. A paper claim should name them as such unless faithful reproductions are added.

### 2. The generic temporal-stability idea is already claimed twice

SWD uses inter-step KL divergence to penalize a position whose token distribution shifts between denoising steps. It derives an expected-KL / conditional-MI identity and an information bound about dependence on remaining masked context.

SAFE counts proposal-token changes across denoising steps, finds high-change groups through support gaps, and only uses them after a consistency check. It reverses certainty-first ordering to open branch points in math/code rollouts.

These are close prior-art collisions with a simple “measure stability between adjacent steps and activate an LF floor when stable” proposal. A new method needs a clearly different objective or control mechanism, plus direct comparison to SWD and SAFE. The user's original A100 CLI workflow and generation budget could support a same-checkpoint / same-seed sampler-only comparison if their implementations can be obtained and ported.

### 3. Stability and entropy are not correctness certificates

The SWD theorem is about dependence on remaining context under its reverse-process assumptions. It does not establish that the current token is true. A prediction can stabilize around a wrong trajectory. SAFE explicitly motivates its intervention with repeated confident wrong solutions. Therefore, an A3 gate or accuracy lower bound must be measured separately.

For lexical predictive distributions, entropy or temporal KL is a distribution-level signal. It does not tell whether a high-probability token is semantically correct. The semantic-uncertainty literature groups semantically equivalent answers before computing uncertainty and reports that this semantic quantity predicts QA accuracy better than comparable baselines. That is evidence for semantic aggregation, not proof that a sampler intervention increases correct-mode coverage.

### 4. Count correctly conditioned diversity, not all output differences

In the project's metric, equal-hit fixes a common number of correct samples and computes expected distinct gold-answer groups by exact sampling without replacement. This separates the event “more samples were correct” from “correct samples covered more groups.” Report Accuracy, Recall@8, number of groups, equal-hit versus every baseline, and performance by gold-answer-count strata together.

Use a qualitative distinction:

| Signal or metric | What it measures | What it does not prove |
|---|---|---|
| Token entropy / inter-step KL | Predictive uncertainty or change under context updates | Factual correctness or correct semantic coverage |
| Surface/lexical diversity | Variation in generated strings | Different meanings or validity |
| Pass@k / potential@k | Whether any correct solution appears in a set | How many correct semantic modes were represented |
| Equal-hit over gold groups | Semantic answer coverage at matched hit count | Non-inferiority in overall accuracy |

### 5. Implications for a potentially distinct method

Simply adding adjacent-step stability, confidence gating, token-change frequency, entropy-based first-position selection, or stochastic position temperature is already covered in prior work. The project-specific opening is the combination of a role-aware lexical opportunity signal with an equal-hit target under explicit accuracy protection. The method would need to do more than reuse an existing stability signal as a trigger.

One mathematically reviewable direction is to define, at each step, a candidate action over the exact two-position set distribution, then optimize a constrained projection. Let \(P_t(S)\) be the baseline probability for a size-2 masked-position subset and \(Q_t(S)\) the intervention distribution. Let \(a_t(S)\) denote the existing STOP-censored lexical opportunity of the leftmost position. Preserve the ordinary-KL projection from the repo's RCD solver and require

\[
\mathbb{E}_{S\sim Q_t}[a_t(S)] \ge \eta\,A_t^2,
\qquad D_{\rm KL}(Q_t\Vert P_t)\le \epsilon_t.
\]

This has an exact per-step feasibility guarantee under the solver, assuming \(A_t=\max_S a_t(S)\) and a feasible baseline support. It does **not** guarantee higher factual accuracy, equal-hit, or A3. Further, its base lexical floor already exists in leftFloor/RCD; changing only its time gate is not a novelty claim. The method contribution must explain a new, independently justified construction of \(\eta_t\) or \(\epsilon_t\), then show it improves correct-group coverage under the empirical A3 constraint.

### 6. Essential baselines and ablations

- Current project references: Det, PL15, EGI, TLC10, and matched internal RCD-05 / RCD v2.
- Novelty check references: SWD and SAFE/frequency-aware remasking.
- Ablate the stability signal and the lexical-opportunity floor separately.
- Compare against confidence only, inter-step KL, proposal-change frequency, and the proposed combined rule at matched NFE, seed, temperature, and model revision.
- Report whether stability is measured on full vocab distributions, top-K-renormalized distributions, or sampled tokens. These are distinct signals.
- Keep the one-seed then three-seed screen, but treat all development results on the same 30 prompts as exploratory. A final claim needs untouched prompts and preferably both LLaDA and Dream.

## Falsifiable hypotheses from the source check

- H1 (prior-art): an inter-step KL gate alone is distinct from SWD. **Refuted.**
- H2 (prior-art): a proposal-change-frequency gate alone is distinct from SAFE. **Refuted.**
- H3: semantic answer-group equal-hit conditional on gold-correct samples is evaluated by EGI, TLC, SWD, or SAFE. **Not located in these sources.** This is a bounded gap worth testing, not a novelty finding.
- H4: token-level stability guarantees factual accuracy. **Unsupported.** No source found establishes this.

## Sources

- [EGI: Low-Confidence Remasking Traps Flexibility](../sources/21_egi.md)
- [TLC: A Tale of Two Temperatures](../sources/22_tlc.md)
- [SWD: Stability-Weighted Decoding](../sources/23_swd.md)
- [SAFE: Test-Time Scaling with Frequency-Aware Remasking](../sources/24_safe.md)
- [Semantic Uncertainty](../sources/25_semantic_uncertainty.md)
