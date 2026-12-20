# F1 · Local stability and confidence do not establish novelty or equal-hit gains

## Research question

Is it novel to use confidence and temporal stability of a masked position's predictions to choose when or where a dLLM unmasks it, and what can the associated mathematics guarantee for answer-group diversity?

## Finding

The broad signal combination is already prior art. SWD measures inter-step KL at each position and exponentially discounts the base selection score by that instability ([source 23](../sources/23_swd.md)). LESS gates commitment jointly on current confidence, recent top-1 persistence, and inter-step top-K JSD ([source 11](../sources/11_less.md)). RPD combines layerwise prediction stability with final confidence and an upstream-entropy budget ([source 12](../sources/12_rpd.md)). EGI already intervenes on rollout order to increase diversity/solution coverage by sampling first at the highest-entropy position ([source 21](../sources/21_egi.md)). CORD and SAS show that confidence-anchored and learned task-conditioned reveal orders are also active directions ([source 13](../sources/13_cord.md), [source 14](../sources/14_sas.md)).

Therefore, “add temporal stability to confidence/leftFloor” is not a defensible novelty claim. The bounded literature check did not locate these methods evaluating the project's exact target: expected distinct *correct gold answer groups* after equalizing the number of correct outputs. That is a specific gap worth testing, not evidence that no such prior work exists.

## What the mathematical results do and do not say

SWD's inter-step KL result is about information dependence on masked context under its reverse-process setup. Even if its assumptions hold exactly, it does not imply that the current high-probability token is correct or that an early reveal will create a new correct answer group. LESS's JSD and persistence criteria are local stability tests; RPD's upstream entropy criterion is aimed at resolving computational dependencies. Neither method supplies a sign guarantee for equal-hit.

For a prompt and arm, let $h$ be the number of valid correct samples, and let $n_g$ be the number in gold group $g$. At common hit count $m≤h$, the project metric is

\[
U(m)=\sum_g\left(1-\frac{\binom{h-n_g}{m}}{\binom{h}{m}}\right).
\]

This is the exact expected number of distinct gold groups in a uniform size-$m$ subset of observed correct samples. It is not determined by token entropy, confidence, inter-step KL/JSD, or token-ID persistence. Two prompts can have identical local predictive scores but different maps from generated strings to correct gold groups: token alternatives may be synonyms in one case and distinct valid categories in another. Thus no general function of these local scores alone can guarantee a positive $\Delta U(m)$. Those scores also do not by themselves establish non-inferior accuracy; that needs either a complete-path divergence bound tight enough for the margin or the A3 paired gate.

A KL trust region can bound how far a policy moves from its baseline if it is defined over the full relevant output/path distribution, but that bound has no direction: it limits possible change in accuracy, not whether accuracy rises. A one-step action KL does not by itself certify a terminal equal-hit change. Keep the current A3 paired accuracy gate and compute equal-hit directly.

## Research direction that remains distinguishable

Make the **objective/control target** the contribution, rather than another confidence–stability formula. The plausible paper claim is a risk-controlled intervention for equal-hit at matched correctness: increase exposure to candidate answer modes while keeping accuracy within the pre-registered A3 margin. Any position-level “opportunity” score would need calibration against held-out correctness and gold-group outcomes; if it only uses lexical/token proxies, label it a proxy and do not state a theorem about semantic coverage.

For a mathematically clean local component, define a baseline action distribution $p_t(S)$ over the decoder's legal reveal sets $S$, then project to the nearest distribution satisfying a measurable opportunity floor and a risk budget:

\[
q_t=\arg\min_q D_{\mathrm{KL}}(q\Vert p_t)
\quad\text{s.t.}\quad
\mathbb{E}_q[a_t(S)]\ge b_t,\qquad
\mathbb{E}_q[r_t(S)]\le c_t.
\]

For feasible constraints, the KKT form is an exponential tilt of $p_t(S)$ by the two scores. This gives an exact *per-step proxy constraint* under the solver; it does not guarantee A3 or equal-hit. The end-to-end claim must be established empirically with paired prompts, fixed compute, and the equal-hit formula above.

## Implications for the next screen

- Compare the proposed rule against the nearest signal-level baselines: current RCD/leftFloor variants, SWD, LESS, RPD if its implementation can be reproduced, and EGI/TLC10. Keep the partner methods as separate comparators.
- Match checkpoint, sampler, temperature, rollout count, token/NFE budget, and seed. Report Accuracy/A3, Recall, equal-hit, answer-group counts, and per-prompt leave-one-out influence together.
- If compute is limited, retain the one-seed filter; promote a candidate to three seeds only when it passes all unrounded gates and is not driven by a single prompt.
- Treat source code availability differently: LESS and the confidence-remasking study have public repositories; RPD has a public but partial release, with its core entropy gate and decode loop not yet released as runnable implementations.

## Source set and evidence limits

- Direct stability/confidence precedents: [SWD](../sources/23_swd.md), [LESS](../sources/11_less.md), [RPD](../sources/12_rpd.md).
- Order/coverage precedents: [EGI](../sources/21_egi.md), [CORD](../sources/13_cord.md), [SAS](../sources/14_sas.md).
- Counterevidence on setting sensitivity and diversity risk: [confidence-remasking re-evaluation](../sources/15_confidence_remasking.md).

This is a bounded search of primary papers and linked code, not an exhaustive systematic review. The strongest conclusion is the prior-art overlap for generic confidence-plus-stability rules; the exact equal-hit gap remains provisional.
