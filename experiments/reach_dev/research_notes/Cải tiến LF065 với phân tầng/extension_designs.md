# Extending the law-preserving head-token stratification (LF065 / LFstart2) beyond one token

> Paths written as `code` without a link (`colab_runs/leftruns`, `headstrat/cells`) hold per-question results. They stay on our machine and are not in this repository.

Scope: design notes only (no project files modified). Code read: `experiments/reach_dev/strat/run.py` (`uniforms`, `inverse_cdf`, `patched`), `experiments/reach_dev/headstrat/run_local.py`, `experiments/reach_dev/leftloop/policy.py`, `experiments/reach_dev/rollout.py`, `src/llada_sampler.py` (l. 335-392, 590-1095), `src/rac_sampler.py` (`select_stage2_positions`). Numbers marked "computed here" were computed in this research from the 1,000 cells in `experiments/reach_dev/headstrat/cells/` (LFstart2 run: 50 questions x seeds 808/909/1212/1313, arms lf_strat, lf_iid, det, tlc10, egi; Modal L4).

Notation: draw i in {1..8}. U_i = head code of draw i. W_i = all other randomness of draw i (iid uniforms of other positions, `position_rng` row stream). Output Y_i = f(U_i, W_i). For an event A on the final output, h_A(u) = P(f(u, W) in A) (W integrated out), p_A = integral of h_A, and hbar_{A,j} = 8 * integral of h_A over stratum [j/8, (j+1)/8).

---

## Q1. Does the current code stratify the uniform used at the commit step of position 0, and is strat vs iid fair when draws open position 0 at different steps?

### Takeaway
Yes. The current implementation is already the right fix: one stratified uniform per draw is reused at every step for column 0, so whatever step a draw commits position 0 at, the committed token is decoded from that draw's stratified uniform. This is exactly law-preserving for every arm used so far, because nothing before the commit depends on the position-0 candidate. The cells confirm it: everything committed before or at tau0 is bit-identical between lf_iid and lf_strat. The diversity bound holds for any event on the final output, even though draws open position 0 at different steps.

### Cited Findings
- `uniforms(seed, step, ...)` draws per-step iid noise from `gen(step)`, but the head value comes from a separate generator `gen('head')`, which does not depend on `step`. With `strat`, `head = (perm + head)/draws`, then `u[:, 0] = head`. The docstring says "That number does not depend on the step, so it is applied whenever position 0 is revealed." — [strat/run.py](../../strat/run.py)
- The iid arm uses the same reused head value V_i, unstratified. iid and strat share all other noise (common random numbers); only column 0 differs (V_i vs (pi(i)+V_i)/8). — [strat/run.py](../../strat/run.py), [headstrat/run_local.py](../../headstrat/run_local.py)
- `inverse_cdf` runs in token-id order: `cdf = probs.double().cumsum(-1)`, then `searchsorted(cdf, u*cdf[-1], right=True)`. Zero-probability tokens after top-p cannot be selected. — [strat/run.py](../../strat/run.py)
- The default arm is `alg='strict_tpp'`, temperature 0.6, top_p 0.95, 32 steps, 64 tokens, batch 8 (`rollout`). In the sampler, strict_tpp/tpp/tlc rank by `max_prob_gen`, which is computed from `rank_probs` and does not depend on x0. EGI uses entropy at step 1, then max_prob. strict_tpp skips eoser. `stop_candidates` is only built when `alg_temp>0` or sn_coe is on (protocol `alg_temp: 0.0`). RCD/LF selection gets `max_prob`, `sample_probs`, committed `gen_tokens` and `position_rng`, not x0. — [rollout.py](../../rollout.py), [src/llada_sampler.py](../../../../src/llada_sampler.py) l. 640-700, 735-748
- TLC resamples committed tokens with an unseeded `torch.multinomial` only when `tilde_probs_sel` is not None. That happens only when `hazard_eta_max > 0`, which defaults to 0. So TLC commits the patched x0. — [src/rac_sampler.py](../../../../src/rac_sampler.py) `select_stage2_positions`; [src/llada_sampler.py](../../../../src/llada_sampler.py) l. 943-952
- Empirical check (computed here, lf_iid vs lf_strat pairs, 1,600 draws): tau0 (= `order[d][0]`) is equal in 1,600/1,600 draws. Tokens at all positions committed before tau0 are identical in 50,448/50,448 cases, and at positions committed in the same step as tau0, 1,600/1,600. The head token differs in 551/1,600 draws, and later positions differ in only 472/48,752. `RESULTS.md` independently reports the same mean open0 (16.8) for both arms. — `headstrat/cells`, [headstrat/RESULTS.md](../../headstrat/RESULTS.md)
- The earlier PREREG version ("fresh per step") was dropped in Amendment 2: "stratifying every (step, position) does not carry the bound to the final answer (K=2 counterexample: 0.50 vs 0.75 iid)". — [strat/PREREG.md](../../strat/PREREG.md)

### Inferences
- **Why the per-draw law is exact.** Before position 0 commits, U_i is never used by anything that persists: the candidate is discarded and no selection score reads it. So tau0 and the distribution p_{tau0} at position 0 are functions of W_i alone. Since U_i is uniform and independent of W_i, F^{-1}_{p_{tau0}}(U_i) ~ p_{tau0}, the same as a fresh Categorical draw. After the commit, everything is ordinary. Under these conditions, reusing one uniform across steps gives the same law as the original sampler.
- **Why the diversity bound survives different commit steps.** The draws are conditionally independent given (U_1..U_8), and each uses the same map f. So P(no draw in A | U) = prod_i (1 - h_A(U_i)). Under permuted stratification each stratum holds exactly one independent jittered point, so P(no draw in A) = prod_j (1 - hbar_{A,j}) <= (1 - p_A)^8 by AM-GM. The per-draw differences in tau0 and context are absorbed into h_A. The bound therefore holds for any event on the final output, including "correct group g", not only events decided by the column-0 draw. Expected distinct groups = sum_g [1 - prod_j (1 - hbar_{g,j})] >= iid.
- **What different tau0 does change.** The size of the gain, not its sign. The gain (1-p)^8 - prod_j (1 - hbar_j) grows with the spread of hbar_j across strata. Draws that commit at different steps have different CDFs, so the map from u to token is smeared across contexts. This is the lever that vocabulary ordering (Q3) acts on.
- **Alternative that would be worse.** "Stratify the uniform of the commit step" with a fresh permutation per step makes the 8 commit-time uniforms non-stratified jointly whenever draws commit at different steps: two draws can land in the same stratum. The current reused-code design keeps exactly one draw per stratum. No fix is needed.
- **Preconditions to assert in any extension** (they hold for det, rcd05/LF*, tlc10, egi as configured):
  - (C1) no selection or commit decision reads x0 at uncommitted positions: no `maskgit_plus`, no eoser with non-strict alg, `alg_temp = 0`/no `preserve_stop_commitments`, `hazard_eta_max = 0`, no sn_coe;
  - (C2) rows are processed independently and identically;
  - (C3) the code generator ('head' key) is independent of all other noise.

  A cheap runtime guard: in paired arms, assert `order[d][0]` and every token committed at or before tau0 are equal. This is the check above.
- The guarantee does not cover equal-hit (EH), which is a conditional, normalized metric. EH gains are empirical only.

### Gaps
- I did not trace `select_rcd_positions_batch` line by line. The claim that it reads no x0 rests on its call signature (it is passed no x0) plus the identical-prefix check above.
- The hashing of `seed:key` and CUDA Philox streams were not re-derived. Independence of the 'head' generator from the per-step generators is assumed from the distinct hash keys.

---

## Q2. Multi-position stratification (Latin hypercube, scrambled Sobol / rank-1 lattices over the first k positions or "first committed positions"): what survives?

### Takeaway
Per-draw law survives in every variant where each position's code is reused across steps and rows are marginally uniform with independent coordinates. That covers LHS and Owen-scrambled nets. The "coverage >= iid" guarantee survives only for events that depend on a single coordinate. For events that depend on two or more answer positions, LHS and nets can be worse than iid. Use a nested 1-D code (arithmetic-style residual chaining, Q5/D1) for multi-position stratification. It keeps the any-event bound.

### Cited Findings
- Latin hypercube samples and (t,m,d)-nets are in general not negatively orthant dependent. LHS is only gamma-negatively dependent, with gamma <= e^d in dimension d. — [Gnewuch, Wnuk, Hebbinghaus, arXiv:2104.10799 (abstract)](https://arxiv.org/abs/2104.10799)
- Owen (1997), as reported by secondary sources: for any n and any integrand, Var_LHS <= n/(n-1) Var_MC. This is a variance (mean-estimation) statement, not a coverage statement. — [search summary; secondary attribution](https://arxiv.org/pdf/2104.10799); primary not accessed (see Gaps)
- The project's own PREREG records a K=2 counterexample: stratifying every (step, position) gives 0.50 vs 0.75 iid on the final answer. — [strat/PREREG.md](../../strat/PREREG.md)
- Toy simulation (computed here, pure Python, 40k reps, 8 draws). For a 2-D event "(u1<.5) XOR (u2<.5)" with p = .5: P(some draw hits) is 0.9853 under LHS vs 0.9959 iid. LHS is worse than iid.
- Answer structure in the LFstart2 cells (computed here, 8,000 draws over all arms): answer length before the first stop token is 1 token in 3,758 draws, 2 in 2,319, 3 in 1,059, 4 or more in about 840. In lf_iid, position 1 commits before position 0 in 524/1,600 draws.
- The group is almost a function of the head token (computed here). Among same-head pairs of draws within a block, only 88/2,861 (lf_iid) and 81/2,716 (lf_strat) end in different groups (about 3%).

### Inferences
- **Design D4 (LHS / scrambled net over positions 0..k-1).**
  - What is stratified: one reused code per position j in 0..k-1 per draw, `U[:, j] = (perm_j + V[:, j])/8`, with independent perms (LHS), or rows of an Owen-scrambled (0,3,k)-net in base 2.
  - Law: preserved, since each row is uniform on [0,1]^k with independent coordinates, and C1 holds per position (each position's code is unused until it commits).
  - Guarantee: the bound holds only for events determined by one position's code. None holds for multi-token answers (XOR counterexample; non-NOD result).
  - Cost: same as now, one line in `uniforms`.
  - Risk: coverage can drop for multi-token groups.
  - Expected gain: small, since the group is about 97% decided by the head.
  - Verdict: not recommended; dominated by D1.
- **The underlying reason.** The AM-GM proof needs one scalar code per draw, with exactly one independent point per stratum. A nested 1-D code (Q5) keeps that structure for the whole output. Product-space designs do not.
- **"First committed position(s)" as the stratified coordinate** is law-preserving if the code is consumed by whichever tracked position commits first (see D1b in Q5). It stays 1-D, so the any-event bound holds. Its downside is that in about a third of draws position 1 commits first and would take the high bits, while the head is what determines the group.

### Gaps
- Owen's 1997 n/(n-1) result was not read in primary form. It is not needed for the coverage argument.
- No literature found on coverage (union-probability) guarantees for scrambled nets with 8 points in 2-D beyond the non-NOD result.

---

## Q3. Stratifying in a better coordinate: vocabulary ordering for the inverse CDF (id vs probability-sorted vs semantic)

### Takeaway
Ordering never affects the law or the guarantee, provided the permutation is measurable with respect to the prompt or W_i and independent of U. It does change the size of the gain. Sorting by the current step's probabilities, per draw and per step, can destroy the gain when the mode flips across commit contexts. Use a fixed per-question order instead. The obvious key is the step-0 distribution at position 0, which is identical for all 8 draws (all-mask canvas). The remaining headroom for any law-preserving coupling is small, though (Q6), so expect at most a modest effect.

### Cited Findings
- Arithmetic sampling fixes an ordered vocabulary but does not analyze whether the ordering matters. — [Vilnis et al., arXiv:2210.15458v2 (HTML)](https://arxiv.org/html/2210.15458v2)
- Quasi-random multi-sample inference uses random vocabulary orderings. It suggests a semantically based ordering "might improve diversity and performance", but leaves this to future work. Gains are smaller on constrained tasks (CommonsenseQA +0.1 for Gemma-7B, +1.05 for Llama-2-7B) than on GSM8K (+4.75 / +3.25 at 40 samples). — [arXiv:2411.06251v2](https://arxiv.org/html/2411.06251v2)
- Toy simulation (computed here): two equally likely commit contexts with p(F) = .7 / .3 (the mode flips). With a fixed (id) order, stratified P(some draw = F) = 1.000 vs 0.9966 iid. With a per-context probability sort, it is 0.9963, so the gain is gone.
- Current code: `inverse_cdf` uses raw token-id order over `sample_probs` (top-p 0.95, T 0.6, so the support at position 0 is small). — [strat/run.py](../../strat/run.py)
- Distinct head tokens per block (computed here): lf_iid 2.655, lf_strat 2.85. The plug-in union-bound ceiling for heads, sum_t min(1, 8 p_t) with p from lf_iid draws, is 2.905, and 2.965 with pooled draws. Heads have more remaining headroom than groups.

### Inferences
- **Why order matters.** Token k occupies [S_k(W), S_k(W) + p_k(W)), where S_k is the mass of tokens ordered before k. hbar is concentrated, which gives a larger gain, when S_k varies little across contexts W. Under a fixed order, the first token has S = 0 in every context and the last has S + p = 1, so both are anchored. Middle tokens are smeared by the variance of the mass before them. A per-step probability sort makes S depend on the ranking, which flips across contexts, and that can make h flat.
- **Design D2 (fixed per-question order for column 0; optionally the chain positions in D1).**
  - What: a permutation sigma of the vocabulary used inside `inverse_cdf` for column 0.
  - Variants:
    - (a) prior order: `sigma = argsort(-p_step0[row0, pos0], stable)`;
    - (b) two-ended order: ranks 1,3,5,... from the front and 2,4,6,... from the back, so the two most likely heads are both anchored;
    - (c) group-aware order: tokens whose decoded strings normalize to the same answer string are made adjacent, and groups are ordered by summed step-0 mass;
    - (d) embedding order: a 1-D projection (PCA/Fiedler) of output embeddings of the top-M tokens.
  - Law: exact. sigma is a deterministic function of the prompt (the step-0 canvas is all masks, so the logits are the same for every draw and seed; use row 0 to avoid bf16 row nondeterminism). Any fixed bijection preserves an inverse-CDF law.
  - Guarantee: unchanged (any-event, >= iid).
  - Cost: about 10 lines, one argsort per question, no extra forward passes.
  - Risk: low. A worse order can only shrink the gain, and the result stays >= iid.
  - Pseudo-code inside `patched`:

    ```python
    if step == 0: st['sigma'] = p[0, 0].argsort(descending=True, stable=True)   # (a)
    s = st['sigma']
    k = inverse_cdf(p[:, 0][:, s], u[:, 0])     # decode in sigma order
    x[:, 0] = s[k]
    ```

    `chosen_*_probs` are re-gathered as now.
- Do not use per-step, per-draw probability sorting. It is law-preserving, but by the toy above it can cancel the coupling.
- Variant (c) matters only when several head tokens map to one group. The 97% same-head → same-group figure suggests the reverse case is the common one, so (a)/(b) are the main candidates.

### Gaps
- No published comparison of vocabulary orderings for arithmetic or stratified sampling was found. The only statement is the future-work remark in arXiv:2411.06251.
- The position-0 support size at the commit step is not logged in the cells, so how much (a) vs id order matters cannot be measured without a logging run (T2 in Q6).

---

## Q4. Coupling the unmasking order (which step position 0 opens at) across draws

### Takeaway
This can be made law-preserving by driving the "open position 0 now?" decision with a reused per-draw clock uniform: sequential inverse transform of the hazard. To keep the any-event bound, the clock must be nested into the same 1-D code rather than given a second independent stratified coordinate (a 2-D LHS loses the bound). The effort is high, because it requires conditional subset sampling inside the RCD/LF selector. The gain is capped by the same small ceiling as every other law-preserving coupling (Q6). Rank: low.

### Cited Findings
- LF/RCD selection is a solver output (`_solve_uniform_k_batch`, `a_rows`, `eta`, squared floor) followed by a random draw with `position_rng`. The trace logs `pos0_prob` per step. — [leftloop/policy.py](../../leftloop/policy.py), [src/llada_sampler.py](../../../../src/llada_sampler.py) l. 735-748
- Mean open0 step (computed in RESULTS): lf_* 16.8, TLC10 19.7, EGI 9.2, Det 31.7. The head-stratification effect is absent for Det. — [headstrat/RESULTS.md](../../headstrat/RESULTS.md)

### Inferences
- **Design D3.**
  - Clock: per draw, a reused E_i = -log(C_i). Position 0 opens at the first step t where sum_{s<=t} -log(1 - q_s) >= E_i, with q_s = P(position 0 in subset at s | history) from the solver. The rest of the subset is then drawn from the solver's conditional given position 0 in/out.
  - This is an exact sequential inverse transform, so the per-draw law is preserved.
  - Coupling: either nest it (code high bits → open time via arithmetic decoding of the Bernoulli sequence; residual → head token), which keeps the 1-D bound, or stratify C separately (2-D), which loses it.
  - Cost: requires conditional subset sampling for the k=2 subsets of the uniform-k solver, plus a code path for every policy variant. Several hundred lines, plus re-validation of `floor_viol` and convergence asserts.
  - Risk: implementation bugs that silently break the law. Spending code bits on timing reduces the head's stratification.
  - Expected gain: at most the Q6 ceiling (about +0.05 groups per question), probably less.
- Cheaper diagnostic before building it: in T2 logs, measure how much the head distribution depends on tau0 (e.g., TV distance between p_{tau0} for early vs late openers in the same question). If that dependence is small, time coupling cannot help.

### Gaps
- No literature found on coupling unmasking orders across parallel draws for masked diffusion models.
- The solver's joint subset distribution was not inspected, so the conditional-sampling feasibility is assumed, not verified.

---

## Q5. Arithmetic sampling as the full-sequence version: does it apply to masked diffusion with random commit order?

### Takeaway
The mechanism transfers: nested inverse CDF with residual rescaling, decoded in commit order. It is law-preserving if the residual advances only when a tracked position actually commits. A shared codebook (each draw a deterministic function of its code) is not available unless all position-selection randomness is also decoded from the code, which spends high bits on irrelevant early decisions. The practical version is a head-first nested code over the answer span (D1). It keeps the any-event bound and costs nothing in GPU time. Its headroom on CoverageQA is small, because the group is about 97% decided by the head. Use permuted-jitter strata, not the paper's shifted lattice: the shifted lattice has no ">= iid" guarantee.

### Cited Findings
- Codes: randomly shifted lattice c_i = i/(N+1) + b (mod 1), with one shared offset b ~ U(0,1). Decoding: choose X_t = v_i with w_i < c_t < w_{i+1}, rescale c_{t+1} = (c_t - w_i)/(w_{i+1} - w_i), stop at EOS. — [Vilnis et al. 2023, Def. 3 and Alg. 1](https://arxiv.org/html/2210.15458v2)
- Guarantees (prefix-tree setting): Prop. 5 says a prefix with P(x) < n/(N+1) is never sampled more than n times. Prop. 6 says a prefix with P(x) > n/(N+1) is sampled at least n times. Prop. 3 says the sample mean is unbiased and consistent. The paper discusses neither floating-point precision nor non-autoregressive or arbitrary orders. — [arXiv:2210.15458v2](https://arxiv.org/html/2210.15458v2)
- Published at ICML 2023 (PMLR 202). Reported WMT results: more than halves the std of expected-BLEU estimates, closes up to 63% of the BLEU gap to beam search. — [PMLR](https://proceedings.mlr.press/v202/vilnis23a.html), [arXiv abstract](https://arxiv.org/abs/2210.15458)
- Toy simulation (computed here, 8 draws). For a periodic event set of measure .24 aligned with the lattice period: shifted lattice 0.24, iid 0.887, permuted stratification 0.89. The lattice can be far below iid.
- Commit order in LFstart2 is random: position 1 commits before position 0 in 524/1,600 lf_iid draws (computed here).

### Inferences
- **Why a shared codebook fails here.** Vilnis's Props 5-6 rely on all draws sharing one deterministic map c → sequence, so prefix sets are contiguous intervals. In the LLaDA patch each draw has its own W_i (iid noise of other positions, `position_rng`), so every draw has a different codebook. Only the in-expectation AM-GM bound (Q1) survives, and it requires independent jitter per stratum (permuted stratification). By Jensen, a common offset gives no bound, since (1-x)^8 is convex.
- **Design D1 (head-first nested code over the answer span, K = 3 or 4).**
  - What: column 0 decodes from the draw's stratified code c, as now. When position 0 commits at tau0, the residual r = (c·tot - cdf_lo)/p(x) is stored. At later steps, the masked span positions j = 1..K-1 are decoded left to right, nested from r. Span positions before tau0, and at tau0 itself, use the existing iid noise.
  - Why the law is preserved: the residual of a uniform decoded through any CDF is U(0,1) and independent of the token chosen, and of all history measurable before it. If no tracked position commits in a step, the candidates are discarded without influence (C1), so r is kept. If any commits, r ← the residual after the last decode of that step, which is independent of every candidate drawn. Decoding span positions from the head residual before the head commits would break the law: the head's later decode from c would then be dependent on an already committed token.
  - Guarantee: Y_i = f(c_i, W_i), still 1-D. The any-event bound holds. There is no theorem that D1 >= current head-only. Both are >= iid.
  - Precision: track the consumed width (product of p). Fall back to the iid column once width < 2^-40 (still law-preserving, since fresh noise is independent). Use float64 throughout and clamp r to [0, 1-1e-16).
  - Pseudo-code (wraps `patched`; needs the forward pre-hook from `strat/run.py` that stores `seen['x']`):

    ```python
    def nested_patched(original, seed, strat, calls, seen, K=4, MIN_W=2**-40):
        st = {}
        def f(logits, **kw):
            out = original(logits, **kw); t = len(calls); calls.append(t)
            p = out['sample_probs']; D = p.shape[0]
            u = uniforms(seed, t, D, 64, strat, p.device)          # u[:,0] = code c (constant over t)
            masked = seen['x'][:, -64:] == MASK                    # canvas at start of step t
            if t == 0:
                st.update(r=torch.full((D,), float('nan'), dtype=torch.float64, device=p.device),
                          w=torch.ones(D, dtype=torch.float64, device=p.device), prev_masked=masked)
            else:                                                 # settle step t-1
                newly = st['prev_masked'] & ~masked; pv = st['prev']
                h = newly[:, 0]                                   # head committed at t-1
                st['r'][h] = pv['head_res'][h]; st['w'][h] = pv['head_p'][h]
                used = pv['active'] & newly[:, 1:K].any(1)        # chain consumed at t-1
                st['r'][used] = pv['r'][used]; st['w'][used] *= pv['w'][used]
                st['prev_masked'] = masked
            x = inverse_cdf(p, u)                                 # iid cols + head from c
            head_res, head_p = residual(p[:, 0], u[:, 0], x[:, 0])
            active = ~st['r'].isnan() & (st['w'] > MIN_W)
            r, w = st['r'].clone(), torch.ones_like(st['w'])
            for j in range(1, K):                                 # left-to-right nesting within a step
                rows = active & masked[:, j]
                if rows.any():
                    xj = inverse_cdf(p[rows, j], r[rows])
                    r[rows], pj = residual(p[rows, j], r[rows], xj)
                    x[rows, j] = xj; w[rows] *= pj
            st['prev'] = dict(head_res=head_res, head_p=head_p, active=active, r=r, w=w)
            out['x0'] = x  # re-gather chosen_{raw,sample,rank}_probs exactly as patched() does
            return out
        return f
    # residual(P, u, x): cdf = P.double().cumsum(-1); tot = cdf[..., -1]; px = P.double().gather(x)
    #   lo = cdf.gather(x) - px; return ((u*tot - lo)/px).clamp(0, 1-1e-16), px/tot
    ```

  - Cost: no extra forward passes, about 60 lines, plus the hook. `run_local.py` currently passes `seen={}` and registers no hook, so the hook must be added.
  - Risk: bookkeeping bugs (mitigated by the T3 toy test). The headroom is small: same-head pairs end in different groups only about 3% of the time.
- **D1b (code consumed by whichever span position commits first).** Same law argument, but all span positions are provisionally decoded nested from c in each step. The high bits go to the first-committed span position, which is position 1 in about a third of draws. Likely worse than D1 on this task. Mention only as an ablation.
- **D5 (full-sequence arithmetic sampling: all tokens and selection decisions decoded from one code, with lazy random-bit refills when width < 2^-40).**
  - Gives a shared codebook per question, so Vilnis-style deterministic guarantees become available if a lattice is used, at the cost of the >= iid bound.
  - Its high bits are spent on step-0 decisions: which 2 positions open first and the trailing stop tokens. These are irrelevant to the answer.
  - Cost: high (control of `position_rng` and an exact range decoder). Not recommended.

### Gaps
- Vilnis et al. do not treat precision. The 2^-40 fallback rule is this research's choice, not from the paper.
- No work found that applies arithmetic or nested-code sampling to masked diffusion LMs or to arbitrary commit orders.

---

## Q6. How much can any law-preserving extension still gain, and how to validate each extension offline or with a small GPU budget?

### Takeaway
On the LFstart2 data, head stratification already reaches about 75% of the maximum possible gain for any coupling that keeps each draw's law. The union bound caps P(cover g) at min(1, 8 p_g). The bias-corrected ceiling is about 1.66 correct groups per question, against 1.61 for strat and 1.46 for iid. So D1-D5 can add at most about +0.05 groups per question (about +0.25 Recall points), and probably less. Larger gains need either a different per-draw law, retuned to exploit the coupling, or more draws. Validate cheaply in this order: T0 (done), T1 (no model), T2 (one logging run plus exact offline replay of the head), T3 (CPU toy test of D1), then a pre-registered GPU A/B.

### Cited Findings
- Computed here, LFstart2 cells, 50 questions x 4 seeds:
  - correct groups per question: iid 1.46, strat 1.61; unbiased iid prediction from lf_iid draws 1.495;
  - plug-in union-bound ceiling sum_g min(1, 8 p_g): 1.60 with p from 32 lf_iid draws per question, 1.637 with p from 64 pooled iid+strat draws, 1.662 after parametric-bootstrap bias correction (min(1, 8p) is concave, so the plug-in is biased low);
  - Recall@8: iid 7.96, strat 8.71, plug-in ceiling 8.55. Headroom vs strat −0.15, 95% CI [−0.72, +0.40].
- The PREREG already plans a secondary report: "achieved gain against the ceiling min(1, 8*p_group)". — [strat/PREREG.md](../../strat/PREREG.md)
- Cell files store `ids`, `order` (commit step per position), `groups`, `texts`, `seconds`. They hold no probabilities. — `headstrat/cells`
- An LFstart2 rollout takes about 20 s per 8-draw cell on an L4 (cell `seconds`, e.g. 20.4). — `headstrat/cells`

### Inferences
- **The ceiling binds every law-preserving coupling.** For any coupling with fixed marginals, P(some draw in g) <= min(1, 8 p_g). D1-D5 are therefore all capped by the same ceiling, and strat is already near it. The 4-seed effect strat−iid (+0.15 groups, +0.75 Recall) is close to the theoretical maximum for this law and M = 8.
- **Strategic extension D6 (not law-preserving relative to LF065).** Under near-ceiling coupling, coverage of a group behaves like min(1, 8p) rather than 1-(1-p)^8. Mass can then be moved from wrong answers toward the top ~8 groups (lower temperature, smaller eta, later floor start) with less loss of coverage than under iid. Retune T or eta on DEV with the stratified coupling switched on. This is a new sampler and needs its own accuracy guard. It is the only listed lever not capped by the 0.05-group ceiling. Note also that the gain grows with M: with M = 16, groups with p in [1/16, 1/4] gain most.
- **Validation ladder.**
  - **T0 (CPU, done):** paired-arm prefix identity. tau0 equal 1,600/1,600, pre-tau0 tokens equal 50,448/50,448. Make it a standing assert in `analyze.py` for every new coupled arm.
  - **T1 (GPU, no model, seconds):** regenerate the CUDA head uniforms with `uniforms(seed*1000003+offset, 0, 8, 64, strat, 'cuda')[:, 0]` to recover each draw's stratum. Then:
    - estimate hbar_{g,j};
    - check that prod_j (1 - hbar_{g,j}) predicts the observed coverage;
    - measure the stratum→group consistency across seeds (mutual information between stratum and group). This tells how much an ordering change (D2) could still add.
  - **T2 (about 30-60 min A30, one arm):** rerun lf_iid on 50 questions x 2 seeds, logging per draw:
    - the step-0 position-0 distribution (top-p support ids and probs; identical across draws);
    - tau0 and the position-0 support at tau0;
    - supports of positions 1-3 at their commit steps.

    Because tau0 and p_{tau0} do not depend on U (T0), the head token under any ordering (id, prior, two-ended, group-aware) and any coupling (iid, permuted strata, shifted lattice) can be replayed exactly offline by Monte Carlo over U. Groups come from the cell-derived head→group map, which is about 97% determinate. Pick the D2 variant here without further GPU time. D1 cannot be replayed exactly, because later positions depend on the head; this gives only an upper-bound estimate.
  - **T3 (CPU unit test):** a 3-position toy MDM with random commit order, a step-dependent conditional, discarded candidates and a C1-compliant selector. Check (i) the per-draw output law of D1/D2 against exact enumeration (chi-square), and (ii) coverage >= iid for every event of the small output space. Include a deliberately broken variant (span decoded from the head residual before the head commits) and check that the test fails on it.
  - **T4 (GPU A/B, pre-registered):** arms lf065_iid, lf065_strat, lf065_strat_D2, lf065_strat_D1. Same CRN, 50 questions x 4 seeds. About 800 cells x about 20 s ≈ 4.5 h on L4/A30 (more under `rank_chunk_size=1` on the shared A30). Primary metrics: groups and Recall vs lf065_strat. Guard: accuracy difference ≈ 0 by construction. Given the ceiling, power is low: the minimum detectable difference at this n is about ±0.1 groups, larger than the whole remaining headroom. T4 only makes sense for D6-type changes or larger M.
- **Ranking by expected gain / effort** (gain capped by about +0.05 groups per question for all law-preserving designs):

  | Rank | Design | Law | Any-event bound | Effort | Risk | Note |
  |---|---|---|---|---|---|---|
  | 1 | D2(a/b) fixed per-question vocabulary order for the head | exact | yes | ~10 lines, decide via T2 replay | low | best gain per effort; targets head headroom (2.85 vs ~2.9-2.97 distinct heads) |
  | 2 | D1 head-first nested code over span K=3-4 | exact (under C1) | yes | ~60 lines + hook + T3 | medium (bookkeeping) | ~3% same-head pairs diverge, so small |
  | 3 | D6 retune T/eta (or M) under coupling | new law (accuracy must be re-guarded) | yes for the new law | DEV sweep, GPU hours | medium | only lever not capped by the 0.05 ceiling |
  | 4 | D4 LHS / scrambled net over positions 0..k-1 | exact | no (counterexamples) | 1 line | can lose coverage | dominated by D1 |
  | 5 | D3 coupled open time (nested clock) | exact if conditional subset sampling is right | yes if nested | high | high | same cap |
  | 6 | D5 full-sequence arithmetic sampling | exact | yes with jitter, no with lattice | high | high | bits wasted on step-0 decisions |

### Gaps
- The ceiling estimate uses 32-64 draws per question. Rare groups (p < 1/64) are invisible but contribute about equally to iid and ceiling. Groups near p ≈ 1/8 drive the concavity bias, which is corrected only parametrically.
- The ceiling analysis uses the LFstart2 cells, not the new LF065 run (PREREG_LF065, seeds 808-1313 on A30). It should be recomputed when those cells exist.
- T1-T4 cost figures are estimates from L4 cell timings. A30 shared-GPU timings were not measured here.
