# Finding F3 · What the math can and cannot certify

## Verdict

The equal-hit endpoint has a clean finite-sample justification. Local token entropy, confidence, lexical mass, or temporal stability has no theorem-level implication for answer accuracy or distinct correct answer groups. A KL trust region can limit distributional changes only if the divergence is measured on a complete relevant outcome distribution or summed over the adaptive trajectory. None of these inequalities guarantees that the change improves Equal-Hit.

## 1. Equal-Hit is finite rarefaction

For a prompt, let arm A have h_A valid correct outputs, with group counts n_{A,g}. For any integer m≤h_A, a uniformly chosen subset of m output indices contains at least one hit in group g with probability

$$
1-\frac{\binom{h_A-n_{A,g}}m}{\binom{h_A}m}.
$$

Adding those indicator expectations yields

$$
U_A(m)=\sum_g\left[1-\frac{\binom{h_A-n_{A,g}}m}{\binom{h_A}m}\right].
$$

The paired project endpoint evaluates U_A(m)−U_B(m) at m=min(h_A,h_B). At m=0,1, the difference is exactly zero. It asks how many correct categories remain represented if both arms are reduced to the same hit count. It is an observed-sample endpoint, not a causal proof of the sampler's mechanism or an estimate of unseen answers.

The identity is exact because inclusion events need not be independent. For m=2 it equals the difference in without-replacement collision probabilities with reversed sign: U(2)=2−C₂. For m=3, U(3)=3−3C₂+C₃. At larger m, the full group-count spectrum matters.

### Collision metric is insufficient beyond m=2

Take h=12 correct draws. Counts (6,6) have C₂=60/132=0.4545 and U(3)=1.8182. Counts (8,3,1) have C₂=62/132=0.4697 and U(3)=1.85. The first arm has lower pair-collision probability and therefore higher U(2), yet lower U(3). Thus a pairwise collision/Gini-Simpson statistic cannot substitute for the directly computed Equal-Hit metric when m can exceed two.

Cheap secondary descriptive outputs include (a) the entire empirical group-frequency vector, (b) top-group share max_g n_g/h, (c) pair-collision C₂, (d) duplicate-pair count, and (e) U(m) at each feasible m. These are fully determined by already matched outputs and help explain, but do not replace, the primary endpoint.

## 2. Why token-space proxies do not imply semantic diversity

Suppose two unmasked token alternatives are aliases mapped by the answer evaluator to the same gold category. Their token entropy is positive although answer-group diversity is zero. Conversely, two equally probable names may map to distinct gold categories. These cases can have identical token entropy and confidence but opposite Equal-Hit outcomes. An intervention can also raise the chance of selecting a lexically classified token while selecting a wrong entity.

Likewise, low TV between token predictions at the same masked position on adjacent diffusion steps says only that those token distributions are similar. It does not say their mass is correct. Repeatedly stable predictions can be stably wrong. High TV might be useful exploration, useful context integration, or noise. No distribution-only statistic determines which without external labels or a calibrated relationship.

In the previous 32 one-seed screens, 19 variants beat TLC10 on Recall, five beat EGI on Equal-Hit, and none passed all three gates. Across those five, removing covqa_015 reversed the sign of the EGI Equal-Hit difference. These are project observations on DEV and motivate influence checks; they are not proofs of a mechanism.

## 3. Correct scope of a KL/TV argument

For distributions over complete outputs X with candidate Q and reference P, Pinsker gives

$$
|Q(A)-P(A)|\leq d_{TV}(Q,P)\leq\sqrt{D_{KL}(Q\|P)/2}
$$

for every terminal event A, when KL uses natural logarithms. Because accuracy is a [0,1]-valued indicator, the same bound applies to its expected change. The statement has no sign. Diversity can move either way inside that radius.

If the decoding process is adaptive and a KL is measured only for the position-selection distribution at one step, the above terminal bound does not follow. To use it, compute the conditional action-law KL at every visited history and sum its expectation by the KL chain rule. Token emission kernels cancel only when they are identical conditional on the exact same state. Since chosen positions change later mask states, one cannot multiply a single local step KL by an arbitrary horizon and call it a certificate without checking the trajectory factorization and expectation direction.

The resulting total-path bound may be too conservative for a three-point A3 margin. For example, guaranteeing a worst-case accuracy loss ≤0.03 by Pinsker alone requires total path KL ≤2(0.03)²=0.0018 nats. Existing per-cell solver KL sums in the project are around 1–4 nats. That disparity warns against presenting a local solver KL budget as a strong accuracy guarantee. A3's paired bootstrap remains the meaningful empirical criterion.

## 4. Practical method implication

A label-free rule may use position stability to decide when to intervene, but its paper claim should be limited to a sampling heuristic until tested. One exact formulation is the KL projection

$$
q^*=\arg\min_q D_{KL}(q\|p)
\quad\mathrm{s.t.}\quad
\mathbb E_q[a(S)]\geq b,\quad q\in\Delta,
$$

where p(S) is the baseline distribution over the selected K-position subset and a(S) is the already available lexical opportunity of its leftmost position. If feasible and regular, the KKT solution is q*(S)∝p(S)exp(λa(S)), λ≥0, with λ=0 when the constraint already holds. Add a state-based gate such as same-position TV≤τ only as a hypothesis. Feasibility, exact KL, expected exposure, and any output-side stop/format constraints can be checked on the A100 with existing signals.

To preserve scientific rigor cheaply, screen on one seed, pair against Det for A3, EGI for Equal-Hit, TLC10 for Recall, and RCD-05/RCD v2 for internal comparison. Promote only candidates that pass every unrounded gate. Check complete category counts, top-group share, m≥2 coverage, tier >15, per-seed direction, and leave-one-prompt-out influence. Then add two seeds and reapply the gates. Still run a final held-out prompt set before publication. Do not use a stability score as evidence for semantic correctness or claim the method is novel without the literature search.

## Sources

- [Hurlbert 1971](../sources/31_hurlbert_1971_rarefaction.md) gives the expected-richness subsampling identity and defines collision-style encounter diversity.
- [Chao and Jost 2012](../sources/32_chao_jost_2012_coverage.md) details how sample completeness affects richness comparisons.
- [Berend et al. 2014](../sources/33_berend_harremoes_kontorovich_pinsker.md) states Pinsker and its scope for distributions.
