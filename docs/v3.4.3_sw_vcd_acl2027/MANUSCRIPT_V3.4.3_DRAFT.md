# Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models

*Working paper · 16 December 2026 · Development evidence and prospective intervention design*

## Abstract

How many distinct correct answers can a user obtain from a fixed language model? On 20 CoverageQA validation questions, two decoding policies for Dream each produced 100 correct responses in 160 draws. They reached 31 and 37 distinct question–answer groups. After matching correct draws within each question, the expected counts were 30.88 and 35.48. On LLaDA, an increase in group count coincided with a small decline in mean recall. We separate correct-answer yield from concentration among correct answers and trace how a masked diffusion decoder chooses which predictions to write. Selecting positions independently of sampled token identity preserves each selected position’s local sampling law. It leaves the order of writes free to affect later predictions and the visible answer. We propose Role-Constrained Decoding (RCD) to test whether competition between content and termination contributes to this residual effect. Its constraint concerns lexical writes. Recovery of distinct correct answers remains an empirical hypothesis.

## 1. Introduction

On Dream, a change in decoding produced six more distinct correct groups at the same total yield. On LLaDA, group count and mean recall moved in opposite directions. Why can counting correct draws alone miss these differences?

Suppose a user asks for an example of a nonmetal. An assistant that repeats “oxygen” may answer correctly every time while leaving other valid options unexplored. The distinction matters whenever repeated sampling is meant to uncover alternatives. A decoder can improve coverage by making fewer mistakes, by distributing its correct responses across more groups, or by doing both.

A masked diffusion language model predicts many positions at once. At each step the decoder writes only some of them. Two decisions matter. First, a candidate may lose its chance to be written because of its own sampled identity. Second, the selected positions determine what context becomes available and where a stop can truncate the displayed answer. Both decisions recur throughout generation.

We make three contributions. **First**, we compare answer coverage under fixed weights and matched sampling budgets, separating yield from within-valid diversity. **Second**, we relate a local selection identity to replay and test whether ordering still matters after removing sampled-token filtering. **Third**, we derive an intervention that controls exposure to stopping and the opportunity to write content. We specify how to distinguish improved usability from recovery of valid alternatives.

![](figures/fig1_mechanisms.png)

**Figure 1. Two decisions at each write.** We compare token selection rules on shared predictions and measure their outputs. The dashed arrow marks the hypothesis that competition with stopping changes which correct groups survive. Each write can also change later predictions through context.

## 2. Related work

[Jeon et al.](https://arxiv.org/abs/2609.34509) show how low-confidence remasking (LCR) filters sampled tokens and study top-probability position selection (TPP) and entropy-guided initialization. [Olausson et al.](https://arxiv.org/abs/2604.09921) study how tempering position selection changes exploration. These results motivate comparing acceptance rules at a fixed ordering temperature, then varying order under the same acceptance rule.

[Che et al.](https://arxiv.org/abs/2610.24795) separate model beliefs from sampler-induced behavior. [Fan et al.](https://arxiv.org/abs/2612.16437) connect commitment schedules to premature termination and repetition across canvas lengths. Our question concerns the distribution over multiple correct groups after sampled-token filtering is removed. More substantive text can still repeat a single answer.

## 3. Measuring reachability

For a fixed question, decoder and checkpoint, let $V$ denote a correct response and $G$ its annotated equivalence group. Write $a=P(V=1)$ and $\pi_g=P(G=g\mid V=1)$ when $a>0$. A draw reaches group $g$ with probability $a\pi_g$. Summing the indicators of seeing each group at least once in $K$ independent draws gives

$$
\mathbb E[N(K)]=\sum_g [1-(1-a\pi_g)^K].
$$

A question with zero yield contributes zero groups. We sum observed counts across questions and separately average each question's count divided by its number of annotated groups (macro Recall@K). A group on a short answer list therefore contributes more to macro recall.

**Equal-hit comparison.** For each question use the smaller hit count $m$ across the two policies. In an arm with $n$ hits and counts $n_g$, the expected number of groups in a uniform subsample without replacement is

$$
U(m)=\sum_{g:n_g>0}\left(1-\frac{\binom{n-n_g}{m}}{\binom n m}\right).
$$

Set $U(0)=0$. Only questions with $m\ge2$ can distinguish concentration. The budget depends on the pair. Comparing totals across different pairs as if they shared a common budget would be misleading.

**Open-ended answers.** On INFINITY-CHAT, a usable response must be substantive and have four-gram repetition below 0.05. For each prompt, SVP averages semantic distance over all pairs, assigning zero to pairs containing an unusable response. We also report the usable-pair fraction and distance conditional on usability. Conditional distance is undefined with fewer than two usable draws. This filter does not establish factual correctness.

## 4. Mechanistic analysis

### 4.1. RQ1 — Can a decoder change the answers reached?

We compare Dream-v0-Instruct-7B and LLaDA-8B-Instruct policies within checkpoint. The [B1-A panel](../../results/phase_b_gate_b1/GATE_B1_REPORT.md) uses 20 validation questions, eight draws each, seed 42, BF16, a 64-position canvas, 32 denoising steps, sampling temperature 0.6 and nucleus threshold 0.95. Both policies in Figure 2 use stochastic Plackett–Luce ordering at temperature 0.20 (PL20). LCR scores the sampled token. Strict TPP scores the most probable token at each position.

![](figures/fig2_yield.png)

**Figure 2. Same weights and draw budget.** On Dream, the total number correct is identical. The group advantage persists after matching hits separately on each question. On LLaDA the direction of the group difference also persists, with fewer correct draws under TPP.

For Dream, macro Recall@8 rises from 8.60% to 9.80%. Of 20 questions, 15 have at least two matched hits. The equal-hit difference is 4.60 groups in total. These are exploratory data. An exact two-sided paired sign flip gives an unadjusted $p=0.046875$ for equal-hit counts. None of the four original validation contrasts met the joint coverage and accuracy requirements ([closure report](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L101)).

For LLaDA, macro recall moves from 8.19% to 8.04% despite seven additional groups overall. Eight gains on questions with more than 15 annotated groups are offset in macro recall by losing one group on a three-group question. This single loss costs 1.67 percentage points of macro recall. We retain that question and report results by support size.

**Table 1. All six paired comparisons.** Entries show the change from the first policy to the second. Each row uses the same 20 questions. Matched-hit budgets vary by pair. We report unadjusted sign-flip probabilities for the equal-hit difference.

| Model | Change | Δ correct | Δ groups | Δ equal-hit | Raw $p$ |
|:-------|:------------------------|---------:|---------:|------------:|---------:|
| Dream | LCR → TPP, Det | +3 | +2 | +1.79 | 0.500 |
| Dream | LCR → TPP, PL20 | 0 | +6 | +4.60 | 0.047 |
| Dream | Det → PL20, TPP | +3 | +10 | +6.91 | 0.156 |
| LLaDA | LCR → TPP, Det | +2 | +1 | 0.00 | 1.000 |
| LLaDA | LCR → TPP, PL20 | −3 | +7 | +6.00 | 0.125 |
| LLaDA | Det → PL20, TPP | −5 | +6 | +4.25 | 0.375 |

**Scope before instruction tuning.** At temperature 0.6, Dream Base reaches 17 groups versus 43 for Qwen Base, and LLaDA Base reaches 21 versus 44 for Llama Base. Across two temperatures, two of four Base contrasts pass Holm correction on recall ([matched-temperature results](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md)). These comparisons establish a gap in the Base setting. Training and checkpoint differences preclude assigning its magnitude to decoding alone.

### 4.2. RQ2 — Which proposals survive selection?

Fix the pre-draw history $H_t$ and a masked position $i$. Let $X_i$ be its sampled token, $S$ the set of positions written, and $a_t(i,v)=P(i\in S\mid X_i=v,H_t)$. Whenever the position has positive selection probability, conditioning gives

$$
P(X_i=v\mid i\in S,H_t)=
\frac{p_i(v)a_t(i,v)}{\sum_u p_i(u)a_t(i,u)}.
$$

Here $p_i$ is the actual sampling law, including nucleus truncation. Under LCR an unlikely draw can lose to proposals at other positions. Under Strict TPP the score depends on model probabilities before the candidate is drawn. With independent position randomness, $a_t(i,v)$ is constant in $v$ on the support of $p_i$, and the selected token follows $p_i$. The result leaves the probability of choosing $i$ unconstrained.

![](figures/fig3_replay.png)

**Figure 3. Acceptance among sampled non-stop proposals with probability at most 0.3.** Each pair reuses the same states and candidate draws at PL20. These are pooled local frequencies. The proposals are neither independent questions nor verified correct answers.

The archived replay uses four trajectories per prompt and eight candidate resamples per step. In CoverageQA, Dream accepts 791 versus 2,958 of 143,028 tail proposals. LLaDA accepts 31 versus 233 of 13,127. Holding the order temperature fixed gives ratios of 3.74 and 7.52. Comparing deterministic LCR with stochastic TPP would also change the order policy.

**A remaining control.** The [archived replay](02_EVIDENCE_MAP.md) ranks LCR after nucleus truncation and TPP before truncation. B1-A records post-truncation ranking for both. Replay quantifies the difference between those implemented configurations. A common ranking convention is required to attribute the measured magnitude specifically to identity dependence.

At the answer level, changing LCR to TPP under deterministic ranking moves Dream from 25 to 27 groups and LLaDA from 22 to 23. The larger PL20 differences in Figure 2 motivate asking what order alone can change once local filtering has been removed.

### 4.3. RQ3 — Is local fidelity sufficient?

We keep Strict TPP and change only the order policy within B1-A. Dream moves from 27 to 37 groups and LLaDA from 23 to 29. Correct draws increase by three on Dream and fall by five on LLaDA. Only 13 questions per model have two or more hits in each arm.

![](figures/fig4a_order.png)

**Figure 4a. Order under identity-independent selection.** Equal-hit totals move from 26.88 to 33.78 on Dream and from 21.75 to 26.00 on LLaDA. Raw paired sign-flip probabilities for these exploratory contrasts are 0.156 and 0.375. The estimates motivate a mechanism test and leave substantial uncertainty.

Order can affect the answer through at least two paths. A lexical choice can condition subsequent predictions. Alternatively, a stop can consume a write or hide content to its right. In the separate [pre-nucleus factorial](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md#L22), LLaDA's PL20 displacement at sampling and ranking temperature 0.6 is 0.899, of which 0.869 is attributed to stop positions and 0.030 to content. Large changes in position order need not expose different content.

![](figures/fig4b_veto.png)

**Figure 4b. Dream on INFINITY-CHAT.** Preventing a stop at position zero reduces empty draws. Clean rate and SVP remain unchanged at the displayed precision. A one-token fragment can still fail the usability filter.

Broader suppression has costs. In the separate Dream EOSER comparison, short-answer compliance falls from 0.948 to 0.792. Neither diagnostic identifies the effect on correct groups. Our next test asks whether changing commitment at histories where lexical writes are especially unlikely affects which valid answers emerge.

## 5. Role-Constrained Decoding

**Design requirements.** To preserve the local sampling law, choose positions independently of sampled token identity. To retain ordering flexibility, use a stochastic distribution over subsets of the scheduled size. Penalize potential losses at absorbing boundaries and test a lower bound on progress. Minimize displacement from the ordering prior subject to this risk cost and constraint.

Let $M$ positions remain masked and $k$ be the current write budget. For $1\le k\le M$, define $P_\tau(S)\propto\exp(\sum_{i\in S}m_i/\tau)$ on size-$k$ subsets, where $m_i$ is the pre-nucleus maximum ranking probability. A zero budget leaves the state unchanged. Partition the sampling vocabulary, with the mask excluded, into stop, formatting and lexical tokens. Let $e_i$ and $\ell_i$ be stop and lexical probabilities.

**Exposure.** Let $B$ be the earliest committed stop or the canvas length. For $j<B$, let $w_j$ equal lexical probability at a mask and the lexical indicator at a committed token. A stop at $i$ can hide lexical mass to its right. We use the additive proxy

$$
r_i=\frac{\mathbf 1\{i<B\}e_i\sum_{i<j<B}w_j}{\max(1,\sum_{j<B}w_j)},\qquad
\bar R(S)=\sum_{i\in S}r_i .
$$

This proxy can count overlapping losses multiple times. We audit it against first-stop exposure. For the leftmost selected position define $A_1(S)=\mathbf 1\{\min S<B\}\ell_{\min S}$ and $A_*=\max_S A_1(S)$.

**Intervention.** RCD solves

$$
\min_Q D_{\mathrm{KL}}(Q\Vert P_\tau)+\lambda\mathbb E_Q[\bar R(S)]
\quad\text{subject to}\quad \mathbb E_Q[A_1(S)]\ge\eta A_*^2 .
$$

The solution is proportional to $P_\tau(S)\exp(-\lambda\bar R(S)+\nu A_1(S))$. The dual multiplier is zero when the risk-only policy already meets the floor. A suffix dynamic program and a scalar solve with $I$ iterations take $O(kM+IM)$ time without additional model evaluations per decoding step. The [method specification](RCD_METHOD_SPEC.md) details assumptions, numerical checks and the scope of the guarantee.

**What the floor cannot guarantee.** A deterministic article and a position offering four equally likely city names can both have lexical mass one. At equal risk the constraint cannot distinguish them. Nor does a small change in action KL guarantee accuracy. Both the value and the timing of a lexical write must be evaluated on completed answers.

## 6. Evaluating the intervention

### 6.1. Development evidence from the preceding policy

The earlier RAC policy illustrates why the endpoints must be separated. On Dream, relative to PL15 across three development seeds including the selection seed, clean output rises by about 5.4 percentage points while conditional dissimilarity falls from 0.2071 to 0.1964. On the two fresh seeds, equal-hit CoverageQA totals for RAC versus PL15 are 28.58 versus 30.92 on Dream and 27.56 versus 25.00 on LLaDA ([development results](../../results/stage2_phase2c/PHASE2C_REPORT.md)). These comparisons concern RAC. No RCD outcome is available in this draft.

### 6.2. Prospective tests

**Does the constraint act?** Screen $\eta\in\{0.02,0.05\}$ at $\tau=0.15$ and $\lambda=18$. Measure how often the floor binds, its timing, the change in expected opportunity and the action distribution relative to risk-only selection. A large gap to $A_*$ may coexist with a slack floor.

**Does a changed action affect correct groups?** An [earlier pilot](../../results/stage2_phase2a/PHASE2A_REPORT.md#L174) required an intact boundary after the initial step. It captured no CoverageQA forks and just one Dream INFINITY-CHAT prompt. We therefore include the initial state and report how many prompts qualify at each step.

On a shared deterministic TPP trajectory, compare one RCD action against one risk-only action at the first binding history and check a nonbinding history as a negative control. Resume the same continuation policy. In a separate fixed-action experiment, verify the opportunity difference after all companion positions have been added. Report the eligible population and residual imbalances.

For each policy fork, use independent risk-only reference draws to form a shared set of correct groups. Report the probability of a correct answer outside this set, its counterpart conditional on correctness and equal-hit diversity. A novel group is relative to that finite reference set. A change among correct answers can also reflect changes in which draws become correct. We aggregate at question level.

**Is the benefit specific to the constraint?** Compare the selected candidate with risk-only selection and an unconstrained policy calibrated on development histories to match average action KL and exposure. Report remaining imbalance. Evaluate ordering baselines, RAC, EGI and TLC at matched budgets. A direct comparison with Suppress-Release Decoding remains outside the current experiment grid. Report runtime separately from forward counts.

**Table 2. Evidence needed to interpret the intervention.** These are prospective comparisons. Each has a distinct limit on what it can establish.

| Comparison | Observable | Limit on interpretation |
|:------------------------|:---------------------------|:-----------------------------|
| RCD vs. risk only | Change in lexical opportunity | A binding floor need not change a correct group. |
| One-step forks | Correct groups outside a shared reference set | Effects apply to eligible histories. |
| RCD vs. matched control | Equal-hit coverage and accuracy | Residual imbalance may explain differences. |
| RCD vs. RAC | Usable pairs and conditional distance | More usable pairs can raise SVP alone. |

**Evaluation status.** Development shifted the primary confirmatory endpoint to usable open-ended diversity. The [locked evaluation](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) retains RAC pending a formal amendment. It specifies 50 INFINITY-CHAT prompts as primary, 95 CoverageQA prompts as secondary and 30 short prompts for compliance. New seeds on reused validation prompts do not constitute independent prompt confirmation.

## 7. Discussion and limitations

The local identity in Section 4.2 explains why selecting positions without inspecting sampled candidates preserves the selected token distribution. It gives no guarantee that the same positions will be selected, that subsequent histories will agree or that a correct answer will survive a later boundary. The ordering and veto comparisons motivate testing these distinct steps.

The strongest supported conclusion is narrow. At a fixed draw budget, observed answer coverage can differ even when the number correct is the same. The magnitude depends on the model, ordering regime and weighting of questions. Validation uses few questions and several exploratory comparisons. A missed group may have low probability under all policies. Neither token entropy nor a finite set of draws establishes what a checkpoint knows.

If the intervention improves usability alone, the corresponding conclusion concerns yield. If it changes coverage at comparable yield and survives the controls, the interpretation can extend to the tested states, checkpoints and tasks. An inactive constraint or too few eligible histories would leave the mechanism unresolved.

## Appendix. Reproducibility and evidence boundaries

The [evidence ledger](02_EVIDENCE_MAP.md) records all six B1-A contrasts, including unfavorable cells. [Prompt records](../PHASE_I_B1A_CONTRASTS.csv) and [unadjusted statistics](b1a_summary.json) support the plotted comparisons. Each sign-flip test enumerates signs of nonzero paired prompt differences. The original validation decision and its correction family remain unchanged.

**Scoring sensitivity.** A single-letter chemical symbol can match an unrelated word. For example, the pronoun “I” in “I have no idea” matches iodine under the original scorer. Restricting one-character aliases to the entire cleaned answer [changed zero group assignments](b1a_symbol_audit.json) in the 1,280 B1-A draws. Other matching errors remain possible.

[Experimental protocol](03_EXPERIMENTAL_PROTOCOL.md) documents the diagnostic and policy forks, ranking conventions, thresholds and missing outcomes. The [Stage I record](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md) preserves temperature and budget checks, evaluator calibration and additional case studies. [Prior experiments](../../results/stage2_phase2d/PHASE2D_REPORT.md) cover transfer and external baselines. The detailed derivation and proof obligations appear in the [RCD specification](RCD_METHOD_SPEC.md).

## Selected references

- Jeon et al. [Low-Confidence Remasking Traps Flexibility](https://arxiv.org/abs/2609.34509).
- Olausson et al. [A Tale of Two Temperatures](https://arxiv.org/abs/2604.09921).
- Che et al. [Who Gets Unmasked?](https://arxiv.org/abs/2610.24795).
- Fan, Jiang and Lan. [Lost in the Canvas](https://arxiv.org/abs/2612.16437).

See the [project bibliography](references_v343.bib) for model and evaluation references.
