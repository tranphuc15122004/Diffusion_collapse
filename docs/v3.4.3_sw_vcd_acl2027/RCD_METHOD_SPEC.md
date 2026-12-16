# Which Answers Remain Reachable? Role-Constrained Decoding (RCD)

**Stage II-F Method Specification · 16 December 2026 · Fixed mathematical design, open empirical question**

The [Phase I analysis](01_PROBLEM_SCOPE_AND_PAPER_STORY.md) separates sampled-token filtering from the subsequent effects of position choice. A position selector that never inspects the current sampled token can still choose many stop-heavy positions. RCD tests whether protecting lexical writes in these states changes the groups reached by the completed answer. Its bound applies to one scheduled step. Answer distribution, accuracy and final visibility require evaluation.

## Design requirements from Phase I

| Requirement | Evidence or motivation | Design and discriminating test |
|---|---|---|
| Preserve local token fidelity | RQ2, identity-dependent acceptance | Select positions from predictive statistics before observing sampled identities. Compare LCR and TPP at the same order and ranking convention. |
| Retain ordering flexibility | RQ3a, ordering effects after TPP | Use a stochastic conditional-Poisson prior. Compare Det, PL15 and CP15 separately. |
| Control destructive stops | RQ3b, empty-output veto and short-answer cost | Penalize exposure of content to the right of a stop. Compare CP15 with risk-only and report compliance. |
| Protect opportunities to write content | H2b hypothesis about competition | Add a leading lexical floor. Compare against risk-only at the first binding history and test a nonbinding control. |
| Limit unnecessary changes | RQ1, narrow-support accuracy losses | Minimize ordinary KL relative to the ordering prior subject to the risk cost and floor. Check accuracy and the matched unconstrained control separately. |

The objective, solver and theorem statements in §§3–4 are unchanged. The [experimental protocol](03_EXPERIMENTAL_PROTOCOL.md) distinguishes diagnostic intervention, operational adoption and sealed evaluation.

> **Governance & Freeze Status.** The [Stage II-E freeze](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) retains **M3 RAC(3,18)** as the operational Phase C incumbent until Stage II-F validation justifies an amendment. Both sealed splits (`test_unseen`: `95` CoverageQA + `50` InfChat; `short_test_30`: `30` prompts) remain untouched (`0/145` and `0/30`). The earlier exploratory `SW-VCD` formulation is archived at [SW_VCD_DRAFT_ARCHIVED.md](SW_VCD_DRAFT_ARCHIVED.md) (see [Appendix A](#appendix-a-supplementary-proofs-and-why-sw-vcd-was-retired) for why it was retired). Selected algebraic identities and finite-state checks are exercised by [check_rcd_audit.py](check_rcd_audit.py).

---

## 1. Preliminaries, Operational Assumptions, and Role Partition

### 1.1 Canvas, Notation, and Operational Assumptions (`A1–A4`)

Condition throughout on a fixed prompt $q$. Canvas positions are indexed $0, \dots, L-1$, initialized at $z_0 = \mathtt{MASK}^L$ and unmasked irreversibly over $T$ scheduled steps with step write budgets $k_t = |S_t|$ ($\sum_{t=0}^{T-1} k_t = L$, $0 \le k_t \le M_t$). Let $\mathcal{M}_t = \{i_1 < \dots < i_{M_t}\}$ be the sorted eligible mask positions at step $t$ (write $M = M_t$, $k = k_t$ locally) and $\mathcal{S}_k \triangleq \{S \subseteq \mathcal{M}_t : |S| = k\}$ be the set of all feasible subsets. Let $B_t \triangleq \min(\{i : z_{t,i} \in D\} \cup \{L\})$ denote the current absorbing boundary, $\Phi(z_T) \triangleq z_T[0 : B_T]$ the displayed prefix map, and $\mathcal{F}_t = \sigma(H_t)$ the pre-draw history.

| Symbol | Meaning |
| :--- | :--- |
| $q, z_t, H_t, \mathcal{F}_t$ | Fixed prompt, canvas at step $t$, pre-draw history, and $\sigma(H_t)$. |
| $\mathcal{M}_t, M, k, \mathcal{S}_k$ | Sorted eligible mask positions $i_1 < \dots < i_M$, count $M$, write budget $k$, subsets of size $k$. |
| $D, \mathcal{V}_{\mathrm{fmt}}, \mathcal{V}_{\mathrm{lex}}$ | Stop IDs, formatting-only/hidden IDs, and lexical token IDs partitioning $\mathcal{V} \setminus \{\mathtt{MASK}\}$. |
| $B_t, \Phi(z_T)$ | First committed stop position (or $L$), and final displayed prefix $z_T[0:B_T]$. |
| $p_i^{\mathrm{rank}}, p_i^{\mathrm{sample}}$ | Pre-nucleus ranking law ($T_{\mathrm{rank}}$) and actual post-nucleus sampling law ($T_{\mathrm{sample}}$, top-$p$). |
| $m_i, e_i, \ell_i, f_i$ | Ranking mode $\max_v p_i^{\mathrm{rank}}(v)$, stop prob $p_i^{\mathrm{sample}}(D)$, lexical prob $p_i^{\mathrm{sample}}(\mathcal{V}_{\mathrm{lex}})$, formatting prob $1 - e_i - \ell_i$. |
| $\tilde{\ell}_j, D^\ell, r_i, \bar{R}(S), R(S)$ | Pre-boundary lexical indicator/prob, total mass $\sum_{j<B_t}\tilde{\ell}_j$, normalized slot exposure, additive exposure, exact first-stop exposure. |
| $A_1(S), A_*, P_\tau, P_\lambda, Q^*$ | Leading lexical opportunity, maximum feasible $A_1$, Conditional-Poisson prior, risk-adjusted reference, RCD policy. |
| $\tau, \lambda, \eta, \nu$ | Inherited base temperature (`0.15`), exposure aversion (`18`), opportunity floor (`0.02` / `0.05`), and solved dual multiplier ($\nu \ge 0$). |

We impose **four operationally checkable assumptions**:

- **A1 (Irreversible absorbing canvas).** Commitments never overwrite or remask tokens; downstream detokenizers and matchers act solely on $\Phi(z_T) = z_T[0:B_T]$. *(Implementation check: Dream and LLaDA full-canvas sites must enforce $p_i^{\mathrm{sample}}(\mathtt{MASK}) = 0$ at sampling support, just as [block_order_sampler.py](../../src/block_order_sampler.py#L126) masks $\mathtt{MASK}$ explicitly.)*
- **A2 (Factorized post-nucleus token draws).** Conditional on $(H_t, S_t)$, the selected tokens follow $\prod_{i \in S_t} p_i^{\mathrm{sample}}(\cdot \mid H_t)$ with at least one finite non-mask logit per slot.
- **A3 (Identity-blindness).** Subset selection $S_t \sim Q_t(\cdot \mid H_t)$ uses only $\mathcal{F}_t$-measurable quantities and independent position randomness, so $S_t \perp Y_t \mid \mathcal{F}_t$.
- **A4 (Fixed role map and full prior support).** The partition $(D, \mathcal{V}_{\mathrm{fmt}}, \mathcal{V}_{\mathrm{lex}})$ is fixed per model revision, and $P_\tau(S) > 0$ for all $S \in \mathcal{S}_k$.

*What RCD does NOT assume:* RCD never assumes model confidence predicts factual correctness, never equates token entropy with semantic diversity, and never assumes a new stop always harms neighboring masks.

### 1.2 Tokenizer-Audited 4-Tier Role Partition (`MASK -> STOP -> FMT -> LEX`)

Auditing all four target tokenizers (`Dream`, `LLaDA`, `SDAR`, `LLaDA2.0-mini`) revealed two subtle failure modes in naive lexical classification: (i) Unicode category `C*` includes private-use characters (`Co`) used by five genuine LLaDA vocabulary entries, and (ii) `LLaDA2.0-mini` emits `<|role_end|>` (ID `156900`) **166 times** before the configured stop (`156892`) across Phase II-D validation arms, which the renderer hides via `skip_special_tokens=True` in [block_order_sampler.py](../../src/block_order_sampler.py#L353).

Accordingly, every ID $v$ in the effective loaded model vocabulary $\mathcal{V}$ is assigned once at initialization (and frozen with tokenizer/Unicode metadata) by strict precedence:

1. **MASK:** the mask token ID, excluded from sampling support.
2. **STOP ($D$):** explicitly configured absorbing stop IDs (do **not** add non-stop sentinel IDs like `<|role_end|>` to $D$, as that alters boundary semantics).
3. **FMT ($\mathcal{V}_{\mathrm{fmt}}$):** renderer-suppressed special tokens (`all_special_ids` stripped by `skip_special_tokens=True`), unmapped output IDs discarded by the renderer, or tokens that decode cleanly under strict byte-level decoding (distinguishing literal `U+FFFD` from UTF-8 decode errors) whose decoded text satisfies
   ```python
   all(ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf"} for ch in text)
   ```
   This captures `\n`, whitespace, and zero-width `U+200B` without manual token blacklists while preserving private-use (`Co`) and combining marks (`Mn`) as lexical.
4. **LEX ($\mathcal{V}_{\mathrm{lex}}$):** all remaining tokens, including undecodable incomplete UTF-8 byte fragments (conservative default).

Crucially, role classification affects **only position selection**: $p_i^{\mathrm{sample}}(v)$ is never altered or reweighted, so newlines and `U+200B` remain available whenever the model truly intends them. Because individual byte fragments and context-dependent detokenization can differ from final rendered characters, $\ell_i$ is explicitly a **token-level proxy for visible lexical progress**.

### 1.3 Slot Statistics, Exposure, and Leading Opportunity

Write $B = B_t$. Define pre-boundary lexical mass $\tilde{\ell}_j = 1$ for committed lexical tokens ($z_{t,j} \in \mathcal{V}_{\mathrm{lex}}$), $\tilde{\ell}_j = 0$ for committed formatting ($z_{t,j} \in \mathcal{V}_{\mathrm{fmt}}$), and $\tilde{\ell}_j = \ell_j$ for masks. Set

$$
D^\ell \triangleq \sum_{j < B} \tilde{\ell}_j, \qquad r_i \triangleq \frac{\mathbf{1}\{i < B\}\, e_i \sum_{i < j < B} \tilde{\ell}_j}{\max(1, D^\ell)}.
$$

For any candidate subset $S \in \mathcal{S}_k$ with sorted elements $i_1 < \dots < i_k$ and pre-slot survival $s_i(S) = \prod_{m \in S:\, m < i} (1 - e_m)$, define exact exposure $R(S)$, additive exposure $\bar{R}(S)$, and leading visible lexical opportunity $A_1(S)$:

$$
R(S) \triangleq \sum_{i \in S} s_i(S)\, r_i, \qquad \bar{R}(S) \triangleq \sum_{i \in S} r_i, \qquad A_1(S) \triangleq \mathbf{1}\{\min S < B\}\, \ell_{\min S}, \qquad A_* \triangleq \max_{1 \le j \le M - k + 1} \mathbf{1}\{i_j < B\}\, \ell_{i_j}.
$$

Notice $A_1(S)$ is the exact probability that the leftmost selected slot writes a lexical token; in the binary content/stop case ($f_i = 0$), $A_1(S)$ equals the full subset probability $A_{\mathrm{full}}(S) = \sum_{i \in S, i < B} \ell_i \prod_{j \in S, j < i} f_j$ of making any visible lexical write before the first new stop, and generally $0 \le A_{\mathrm{full}}(S) - A_1(S) \le f_{\min S}$.

---

## 2. Empirical Grounding & Minimal Falsifiable Hypotheses (`H1–H3`)

### 2.1 Why Existing Mechanisms Stall or Misalign

1. **Local acceptance (RQ2).** At PL20, the archived matched-state replay changes non-stop tail acceptance by factors of 2.23–7.52 across tasks and models. It used post-nucleus LCR and pre-nucleus TPP. The [evidence ledger](02_EVIDENCE_MAP.md) distinguishes these policy contrasts from the local identity and the proposed common-ranking control.
2. **Gini utility has mixed development evidence (`Stage II-B1 & II-C`):** On `Dream CovQA` (`Seed 42`, [PHASE2B1_GATE1_REPORT.md](../../results/stage2_phase2b1/PHASE2B1_GATE1_REPORT.md)), removing Gini (`a2_rac_r06`, risk-only) yielded **34 Groups** (`Recall@8 0.0984`) vs **28 Groups** for utility-only (`a1_rac_u60`). On `InfChat` (`3-seed`, [PHASE2C_REPORT.md](../../results/stage2_phase2c/PHASE2C_REPORT.md)), `M3` raised `Clean` (`+5.4 pp` Dream, `+5.0 pp` LLaDA) and `P(both)` (`+7.3 pp`, `+8.5 pp`), **but Dream's conditional dissimilarity fell (`0.2071 -> 0.1964`)**, leaving `ΔSVP = +0.0108 (p = 0.21)`.
3. **EOS multiplicity & formatting confounders (`Stage II-C & II-D`):** On `LLaDA CovQA`, `~98%` of canvas slots are saturated `<eos>`, yielding `KL(q||q0) = 0.00215` under `M3` (and `474/480` M3 draws commit EOS before position 0); on `Dream CovQA`, `covqa_112` (`0` vs `1` hit across 3 seeds) accounts for **84%** (`-0.00556`) of `M3`'s `-0.00665` macro-Recall difference vs `PL15`. Within-prompt trajectory audits (`s101+202`) reveal an observational split: non-modal valid answers unmasked earlier on `6/6` perfect-accuracy LLaDA prompts (`-0.62` to `-18.43` steps), whereas mixed-accuracy prompts (`covqa_079`, `covqa_137`) unmasked non-modal answers later (`+4.33`, `+2.53` steps). On `SDAR`, all `95/95` M3 occluded tokens were `\n` (ID 198); on `LLaDA InfChat`, `U+200B` + EOS fell from `18` to `5` cases.
4. **Actual write schedules vary (`Dream`):** Archived `.npz` logs and [model_loader.py](../../src/model_loader.py#L485) confirm Dream's real schedule is `k_t = (1, 2, ..., 2, 3)` (`LLaDA` is `(2, 2, ..., 2)`), requiring a method that behaves consistently for arbitrary $k_t \ge 1$.

*Background relation to 2025–2026 theory:* `FFS` (Che et al., 2026, `arXiv:2610.24795`) and Zhang et al. (2026, `arXiv:2602.00286`) analyze acceptance distortion and parallel total correlation under general reverse kernels, while `LCR/TPP/EGI` (`arXiv:2609.34509`) and `TLC` (`arXiv:2604.09921`) decouple ranking from token temperatures. RCD tests the residual competition hypothesis in variable-length masked decoding. [Fan et al.](https://arxiv.org/abs/2612.16437) address schedule-dependent degeneration. Here we ask whether additional correct groups become accessible at comparable yield.

### 2.2 Hypotheses and possible falsifiers

- **H1, local selection.** At common histories and scoring conventions, candidate-dependent selection can suppress tail proposals. Report selection frequencies under Det and PL20 separately.
- **H2a, residual ordering.** Within identity-blind selectors, changing order may change concentration among valid answers. Use equal-hit coverage within each prompt and report eligibility.
- **H2b, role competition.** Test whether timing of content relative to stop-heavy actions contributes to the residual effect. Changing the lexical context itself is an alternative explanation. Log the full subsets, exposure and confidence differences.
- **H2c, recovery.** Test whether the floor increases valid group coverage at comparable yield and accuracy beyond risk-only and calibrated unconstrained selection. A gain in clean yield alone cannot establish H2c.
- **H3, boundary control.** Test whether penalizing exposure improves usable yield while preserving valid short answers. This can hold even if H2c fails.

For the risk-adjusted policy in §3, record three different quantities at the same history:

$$
D_t=A_*-\mathbb E_{P_\lambda}[A_1],\quad
b_t=[\eta A_*^2-\mathbb E_{P_\lambda}[A_1]]_+,\quad
I_t=\mathrm{TV}(Q^*,P_\lambda).
$$

Positive headroom $D_t$ need not activate the floor. For $A_*=0.9$ and base opportunity $0.10$, both candidate floors are slack. If the action distribution barely changes, a null comparison provides little evidence against H2b. Even an active floor cannot discriminate between two all-lexical positions carrying different semantic information.

---

## 3. Role-Constrained Decoding (RCD): Objective & Exact Algorithm

### 3.1 Conditional-Poisson Prior and Single Constrained Objective

To avoid the combinatorial $k!$ scaling of Plackett–Luce for $k > 2$ and the $n^{-\beta}$ tail collapse of power-law weights $m_i^\beta$, RCD uses the **Conditional-Poisson (MaxEnt) linear-confidence prior** over $\mathcal{S}_k$:

$$
P_\tau(S) \triangleq \frac{1}{Z_\tau} \exp\!\left(\frac{1}{\tau} \sum_{i \in S} m_i\right), \qquad P_\lambda(S) \triangleq \frac{1}{Z_\lambda} P_\tau(S)\, e^{-\lambda \bar{R}(S)}.
$$

For $k=2$ with $x_i = e^{m_i/\tau}/\sum_l e^{m_l/\tau}$ and $x_{\max} = \max_i x_i$, `CP` and `PL` satisfy $\mathrm{TV}(P_{\mathrm{PL}}, P_\tau) \le \frac{1-\sqrt{1-x_{\max}}}{1+\sqrt{1-x_{\max}}}$ (`Appendix A`), differing by `< 3e-5` on filler-heavy canvases and `< 0.09` even with one saturated slot:

| Synthetic $k=2$ confidence configuration | $\mathrm{TV}(P_{\mathrm{PL15}}, P_{\mathrm{CP15}})$ |
| :--- | :---: |
| `61` slots at `0.99`, `3` slots at `0.125` | `0.00000256` |
| `61` slots at `0.99`, `3` slots at `0.50` | `0.00002984` |
| `63` slots at `0.35`, `1` slot at `1.00` | `0.08613704` |
| `127` slots at `0.40`, `1` slot at `1.00` | `0.04780167` |

**The RCD Objective.** Given base temperature $\tau > 0$, exposure aversion $\lambda \ge 0$, and opportunity floor $\eta \in [0, 1)$, RCD solves **one ordinary-KL variational projection**:

$$
Q^* = \arg\min_{Q \in \Delta(\mathcal{S}_k)} \Big\{ D_{\mathrm{KL}}(Q \Vert P_\tau) + \lambda\,\mathbb{E}_Q[\bar{R}(S)] \Big\} \qquad \text{subject to} \qquad \mathbb{E}_Q[A_1(S)] \ge \eta A_*^2.
$$

Its closed-form solution is

$$
Q^*(S) \propto \exp\!\left[\sum_{i \in S}\left(\frac{m_i}{\tau} - \lambda r_i\right) + \nu A_1(S)\right],
$$

where $\nu \ge 0$ is the unique dual multiplier solved automatically from the constraint (zero manual tuning).

**Parameters ($\tau = 0.15$ inherited; $\lambda = 18$, $\eta \in \{0.02, 0.05\}$):**
- $\lambda$ is explicitly decoupled from $1/\tau$: tying $\lambda = 1/\tau \approx 6.67$ fails to protect a $5$-slot state with $e_0=0.30, \ell_0=0.70, D^\ell=4.7$ against four $m=0.30$ content slots (advantage $+0.965$ vs $-1.929$ at $\lambda = 18$).
- **Why the squared floor $\eta A_*^2$ (vs `[A_* - \delta]_+` and $\eta A_*$):** An absolute threshold $[A_* - 0.95]_+$ snaps off completely whenever $A_* \le 0.95$. A linear proportional floor $\eta A_*$ has a singular jump as $a \to 0^+$: on a state where the only lexical slot has $\ell_i = 0.02, e_i = 0.98$ and $P_\lambda(G) = 5\times 10^{-5}$, $\eta = 0.05$ forces selecting that dangerous slot with probability **$5.0\%$** (`4.9%` destructive EOS, `+0.2967` nats KL), whereas $\eta A_*^2$ requires only **`0.1%`** (`+0.002046` nats KL) and smoothly vanishes as $A_* \to 0$.

### 3.2 Ten-Line Exact Algorithm ($O(kM + IM)$, 0 Extra NFE)

```text
1.  Obtain scheduled logits and sorted eligible masks i_1 < ... < i_M.
2.  Compute m, e, ell (from frozen MASK/STOP/FMT/LEX partition) and boundary B.
3.  Compute normalized lexical exposure r_i by one suffix scan; set a_j = ell_{i_j} * 1{i_j < B}.
4.  Set u_j = m_{i_j}/tau - lam * r_{i_j} for j = 1..M.  (If k=0 return empty; if k=M return all.)
5.  Build suffix table E[j, b] = logaddexp(E[j+1, b], u_j + E[j+1, b-1]) for b=0..k  [O(kM)].
6.  Compute d_j = u_j + E[j+1, k-1] for feasible leading indices j = 1..M-k+1.
7.  If A_* = max(a_{1..M-k+1}) = 0 or eta = 0 or softmax(d).a >= eta*A_*^2: set nu = 0;
    else find nu = zeta / A_* by safeguarded Newton on centered logits d_j + zeta*(a_j/A_* - eta*A_*)
    within [0, zeta_hi], where zeta_hi = -log(sum_{j: a_j = A_*} softmax(d)_j) / (1 - eta*A_*).
8.  Sample leading index J ~ softmax(d + nu * a) with position RNG stream         [O(M)].
9.  Sample k - 1 suffix indices sequentially from E[j+1, b_rem - 1] to form S        [O(M)].
10. Sample independent tokens Y_i ~ p_i^{sample} at i in S (token stream) and commit.
```

For block diffusion (`block_length = b` on $[o, o+b)$), replace $B$ by $B^{(b)} = \min(b, \max(0, B_t - o))$ in local coordinates $i' = i - o$, keeping committed in-block lexical tokens in $D^\ell_{\mathrm{block}} = \sum_{o \le j < \min(B_t, o+b)} \tilde{\ell}_j$ (`B_t <= o => Q^* = P_\tau`).

*Prespecified Ablation Only (Excluded from Core):* Adding a left-neighbor term $\mathbf{1}\{i-1 \in \mathcal{M}_t \setminus S\}\ell_{i-1}$ to $r_i$ requires only a 1-bit suffix state $E[j, b, z]$ ($z \in \{0,1\}$), still exact in $O(kM)$, **but is excluded from core RCD** because it remains causally unverified beyond `covqa_090` (`0/4` vs `20/20`) and can reward co-committing adjacent dependent slots under factorized logits (`Arm A3` / `F2` fork only).

---

## 4. Theoretical Guarantees

### Theorem 1 (Commitment Distortion and Identity-Blind Unbiasedness)
Fix step $t$ and history $H_t$ ($\mathcal{F}_t = \sigma(H_t)$). For any slot $i \in \mathcal{M}_t$ with marginal inclusion $\pi_i \triangleq \sum_v p_i(v) a_i(v) > 0$, where $p_i = p_i^{\mathrm{sample}}$ and $a_i(v) \triangleq \Pr(i \in S_t \mid Y_{t,i} = v, H_t)$:

1. $p_{\mathrm{commit}}(v \mid i, H_t) = p_i(v)\frac{a_i(v)}{\pi_i}$, and $D_{\mathrm{KL}}(p_{\mathrm{commit}}(\cdot \mid i, H_t) \Vert p_i) > 0 \iff a_i(\cdot)$ is nonconstant on $\operatorname{supp}(p_i)$.
2. Identity-blindness ($S_t \perp Y_t \mid \mathcal{F}_t$) is sufficient for both marginal unbiasedness $p_{\mathrm{commit}} = p_i$ on every $\pi_i > 0$ slot and conditional joint-product preservation $\Pr(Y_{t,S}=y_S \mid S_t=S, H_t) = \prod_{i \in S} p_i(y_i)$; marginal unbiasedness alone does not imply identity-blindness.
3. Under `LCR` or token-gated selection with fixed tie priority and independent competitor scores, whenever $k_t < M$ and two supported tokens $v_+, v_-$ induce $\mathrm{score}(v_+) > \mathrm{score}(v_-)$ with positive probability of bracketing the $k_t$-th cutoff, $a_i(v_+) > a_i(v_-)$ and $D_{\mathrm{KL}}(p_{\mathrm{commit}} \Vert p_i) > 0$.

*Proof.* Bayes' rule and strict convexity of $u \log u$ give (1); conditional independence gives (2), while the converse holds on three independent fair bits with $k=2$ choosing $\{1,2\}$ when $Y_1=Y_2$ and $\{1,3\}$ otherwise (marginal inclusions $1, 1/2, 1/2$, yet $\Pr(Y_1=Y_2)=3/4$). Coupling competitor scores under monotone top-$k$ gives (3). $\square$

### Theorem 2 (Absorbing Exposure and Approximation Certificates)
For any $S \in \mathcal{S}_k$ under `A1–A3`, let $N_j$ count newly selected stops ($Y_i \in D$) strictly to the left of pre-boundary position $j < B$:

1. **Exact conflict-count bounds:** $R(S) = \frac{1}{\max(1,D^\ell)} \sum_{j<B} \tilde{\ell}_j \Pr(N_j \ge 1)$ and $\bar{R}(S) = \frac{1}{\max(1,D^\ell)} \sum_{j<B} \tilde{\ell}_j \mathbb{E}[N_j]$. Because $\mathbf{1}\{N_j \ge 1\} \le N_j \le k\,\mathbf{1}\{N_j \ge 1\}$,
   $$R(S) \le \bar{R}(S) \le k\,R(S),$$
   with both inequalities tight ($k$ certain stops before one lexical witness achieve $k R(S)$).
2. **Policy discrepancy certificates:** Fix identical $(P_\tau, \mathcal{S}_k, A_1, \eta, \lambda)$ and let $Q_R, Q_{\bar{R}}$ solve the constrained problem under $R$ and $\bar{R}$ respectively, with $\Delta \triangleq \bar{R} - R \ge 0$. Then:
   - *Exact-risk replay certificate:* $D_{\mathrm{KL}}(Q_R \Vert Q_{\bar{R}}) + D_{\mathrm{KL}}(Q_{\bar{R}} \Vert Q_R) \le \lambda\big(\mathbb{E}_{Q_R}[\Delta] - \mathbb{E}_{Q_{\bar{R}}}[\Delta]\big) \le \lambda\,\mathbb{E}_{Q_R}[\Delta]$, hence
     $$\mathrm{TV}(Q_R, Q_{\bar{R}}) \le \frac{1}{2}\sqrt{\lambda\,\mathbb{E}_{Q_R}[\Delta]}.$$
   - *Logit-only arbitrary-$k$ certificate:* Letting $r_{(1)} \ge r_{(2)} \ge \dots$ sort $\{r_i\}$, the earliest selected slot contributes zero $\Delta$, giving
     $$\mathrm{TV}(Q_R, Q_{\bar{R}}) \le \min\!\left\{1,\; \frac{\lambda}{4}\,\mathrm{osc}(\Delta)\right\} \le \min\!\left\{1,\; \frac{\lambda}{4}\sum_{j=1}^{k-1} r_{(j)}\right\}.$$

*Proof.* Conditioning on the first stop in $S$ proves (1). Adding the two constrained KL projection optimality inequalities (since both $Q_R, Q_{\bar{R}}$ are feasible for each other) gives $D_{\mathrm{KL}}(Q_R \Vert Q_{\bar{R}}) + D_{\mathrm{KL}}(Q_{\bar{R}} \Vert Q_R) \le \lambda(\mathbb{E}_{Q_R}[\Delta] - \mathbb{E}_{Q_{\bar{R}}}[\Delta])$. Pinsker's inequality $2\mathrm{TV}^2 \le D_{\mathrm{KL}}$ in both directions gives $4\,\mathrm{TV}^2 \le \text{symKL}$, yielding the replay bound; substituting $\mathbb{E}_{Q_R}[\Delta] - \mathbb{E}_{Q_{\bar{R}}}[\Delta] \le \mathrm{TV}(Q_R, Q_{\bar{R}})\,\mathrm{osc}(\Delta)$ and dividing by $4d$ yields the logit-only bound (`= 0` at $k=1$). $\square$

*Honest limitation:* On $\ell = (0, 0.5, 0, 0, 1, 0)$ ($e = 1-\ell$, equal modal scores, $k=2$, $\lambda=18$), $R(\{2,3\}) = 2/3 < 1 = R(\{0,5\})$ whereas $\bar{R}(\{2,3\}) = 4/3 > 1 = \bar{R}(\{0,5\})$, flipping preferences when multi-stop conflicts overlap—directly tracked by the certificates above.

### Theorem 3 (Minimum-Intervention Opportunity Projection)
Under `A4` with $\eta \in [0, 1)$ and finite prices $(\tau > 0, \lambda \ge 0)$:

1. **Uniqueness & conditional structure:** The RCD optimizer $Q^*$ exists and is unique. Conditional on the leading selected slot $\min S$, it preserves the risk-adjusted suffix law identically: $Q^*(S \setminus \{\min S\} \mid \min S) = P_\lambda(S \setminus \{\min S\} \mid \min S)$, and for any $S, S'$ sharing $(A_1, \bar{R})$, $Q^*(S)/Q^*(S') = P_\tau(S)/P_\tau(S')$.
2. **Binary starvation price:** When $A_1 \in \{0,1\}$, $A_* = 1$, and $p \triangleq P_\lambda(A_1=1) < \eta$, the minimal KL cost is $D_{\mathrm{KL}}(Q^* \Vert P_\lambda) = \mathrm{kl}(\eta \Vert p) = \eta\log(1/p) + O(1)$ (zero if $p \ge \eta$), proving fixed small-KL trust regions cannot overcome severe EOS multiplicity.
3. **Vanishing intervention:** Let $G_* = \{S \in \mathcal{S}_k : A_1(S) = A_*\}$. Whenever $A_* > 0$,
   $$D_{\mathrm{KL}}(Q^* \Vert P_\lambda) \le \eta A_* \log\frac{1}{P_\lambda(G_*)} \le \eta A_* \left(\log\binom{M}{k} + \frac{k}{\tau} + \lambda k\right) \xrightarrow{A_* \to 0} 0 \implies \mathrm{TV}(Q^*, P_\lambda) \to 0.$$
4. **Constrained exposure monotonicity:** At fixed $(H_t, P_\tau, A_1, \eta)$, $\lambda_1 < \lambda_2 \implies \mathbb{E}_{Q^*_{\lambda_2}}[\bar{R}] \le \mathbb{E}_{Q^*_{\lambda_1}}[\bar{R}]$.

*Proof.* Strict convexity of $D_{\mathrm{KL}}(\cdot \Vert P_\lambda)$ on the compact simplex with Slater point $(1-\eta)P_\lambda + \eta \delta_{S_*}$ gives (1); grouping by level sets gives (2). Testing the feasible mixture $\widetilde{Q} = (1-\eta A_*)P_\lambda + \eta A_* P_\lambda(\cdot \mid G_*)$ ($\mathbb{E}_{\widetilde{Q}}[A_1] \ge \eta A_*^2$) and bounding $P_\lambda(S) \ge \binom{M}{k}^{-1} e^{-k/\tau - \lambda k}$ gives (3). Adding optimality inequalities at $\lambda_1, \lambda_2$ proves (4). *(See [Appendix A](#appendix-a-supplementary-proofs-and-why-sw-vcd-was-retired) for the Schur-complement derivative on regular active regions, the timing bound $\Pr(T_{\mathrm{first}} \le n) \ge 1 - (1-\eta)^n$ under persistent full opportunity, and $0 \le A_{\mathrm{full}} - A_1 \le f_{\min S}$.)* $\square$

### Theorem 4 (Exact Scalable Sampling, Dual Bracket, and Block-Local Scope)
For $0 < k < M$, define $E[M+1, 0] = 0$, $E[j, b] = \mathrm{LSE}(E[j+1, b], u_j + E[j+1, b-1])$, and $d_j = u_j + E[j+1, k-1]$:

1. **Single DP & exact sampling:** $E$ is independent of $\nu$, $Q^*(\min S = i_j) = \operatorname{softmax}_j(d_j + \nu a_j)$, and conditional backward sampling via $\exp(u_j + E[j+1, b-1] - E[j, b])$ matches $Q^*$ identically in $O(kM + IM)$ arithmetic ($+O(L)$ canvas scan) with zero extra NFE and i.i.d. draws across $K$ runs.
2. **Guaranteed dual bracket & strict convexity:** When $A_* > 0$ and the floor binds ($\mathbb{E}_{P_\lambda}[A_1] < \eta A_*^2$), $A_1$ is nonconstant on full-support $\mathcal{S}_k$, so the dual is strictly convex at every finite multiplier and its unique normalized root $\zeta_* = \nu A_*$ satisfies
   $$0 < \zeta_* \le \zeta_{\mathrm{hi}} \triangleq \frac{-\log p_*}{1 - \eta A_*}, \qquad p_* \triangleq P_\lambda(A_1 = A_*).$$
3. **Block-local exactness:** Under fixed-block decoding on $[o, o+b)$, clipping to $B^{(b)}$ with $D^\ell_{\mathrm{block}}$ optimizes the exact block-local RCD objective (`B_t <= o => Q^* = P_\tau`).

*Proof.* Grouping subsets by $\min S = i_j$ factors $Q^*$ into $d_j + \nu a_j$ plus an unmodified suffix partition $E[j+1, k-1]$. For (2), centering $x_j = a_j / A_*$ and using $\zeta \mathbb{E}_\zeta[x] \ge \log \mathbb{E}_{P_\lambda}[e^{\zeta x}] \ge \zeta + \log p_*$ yields $\mathbb{E}_{\zeta_{\mathrm{hi}}}[x] \ge \eta A_*$. Block-local exactness follows because completed preceding blocks cannot be occluded; future unprocessed mass $F$ enters only through $R_{\mathrm{global}}(S) = \frac{N_{\mathrm{block}}(S) + F(1-\prod_{i\in S, i<B}c_i)}{\max(1, D^\ell_{\mathrm{block}} + D^\ell_{\mathrm{prev}} + F)}$, which is unavailable without an extra forward and therefore disclosed as block-local scope. $\square$

---

## 5. Compact Stage II-F Validation Protocol

### 5.1 Split Separation (`0` Sealed Access)

| Split | CoverageQA | InfChat | Short32 | Role in Stage II-F |
| :--- | :---: | :---: | :---: | :--- |
| `dev_touched` | `30` | `30` | `24` (`short_suite`) | Parameter screening & calibration (`RCD-02` vs `RCD-05`, $Q_{\mathrm{ctrl}}$). |
| `val_unseen` | `20` | `20` | — | Fresh-seed replication on archived prompts (reported separately from `dev_touched`). |
| Combined dev (`dev + val`) | `50` | `50` | `24` | Descriptive secondary summary only (not independent prompt confirmation). |
| `test_unseen` / `short_test_30` | `95` | `50` | `30` | **100% SEALED** until formal Stage II-E freeze amendment & Phase C. |

### 5.2 Stage II-F0 (Matched-State Replay) & Matched Unconstrained Control

Run Dream and LLaDA on matched scheduled logits across both main tasks, recording the joint distribution of **opportunity deficit $A_* - \mathbb{E}_{P_\lambda}[A_1]$ and risk**, action KL/TV, exact vs additive exposure (`Theorem 2` certificates), $A_{\mathrm{full}} - A_1$, position `0/1` probabilities, and runtime. Compare:
- `PL15` vs `CP15` and `CP10 / CP15 / CP20` sensitivity.
- Exact $R$ vs additive $\bar{R}$, $A_{\mathrm{full}}$ vs $A_1$, squared $\eta A_*^2$ vs proportional $\eta A_*$, and neighbor bit off vs on (`A3` trigger check).

**Control for generic ordering changes:** To test whether RCD recovers valid alternatives specifically through *role decoupling* rather than generic ordering entropy, fewer stops, or longer answers, calibrate a **risk- and displacement-matched unconstrained control** on `dev_touched`:

$$
Q_{\mathrm{ctrl}}(S) \propto \exp\!\left(\frac{1}{\tau'} \sum_{i \in S} m_i - \lambda' \bar{R}(S)\right),
$$

choosing $(\tau', \lambda')$ on `dev_touched` to match RCD's mean action KL (relative to `CP15`) and mean expected lexical exposure, then freezing $(\tau', \lambda')$ before evaluation and reporting any residual imbalance.

> *Manuscript framing paragraph:* "To isolate the contribution of role-constrained commitment, we compare RCD with an unconstrained stochastic selector calibrated on development states to match its average ordering displacement and boundary exposure. Both policies use identical model predictions, token sampling distributions, and inference budgets. We test whether RCD preferentially restores lexical commitment opportunities in previously starved states and whether these improvements translate into greater valid-answer coverage at matched correct-answer yield. We report length, repetition, accuracy, and residual calibration differences separately."

### 5.3 Stage II-F1/F2/F3 Matrix, B200 Engineering, and Adoption Guardrails

1. **Stage II-F1 (`8` core arms, `K=8`, `T_rank = T_sample = 0.6`, real schedules `Dream (1,2,...,2,3)` & `LLaDA (2,...,2)`):**
   - `B0` (`Strict Det`), `B1` (`PL15`), `B2` (`M3 RAC(3,18)`), `A0` (`PL15 + exact risk 18, Gini=0` — directly isolates Gini), `A1` (`CP15`), `A2` (`CP15 + additive lexical risk 18`), **`RCD-02`** ($\eta=0.02$), **`RCD-05`** ($\eta=0.05$). (Run `Q_ctrl` alongside the winning RCD candidate; run `A3` neighbor bit only if `F0` + `F2` forks justify it.)
2. **Stage II-F2.** Run fixed-pair repeats at the initial state and separate one-step policy forks at first binding and first nonbinding histories. For the opportunity pair verify a positive full-subset difference after sharing companions. For policy forks use independent risk-only reference draws, a common Strict Det continuation and the same pre-action history. Record yield, correct groups outside the reference set, conditional novelty, equal-hit totals and pairwise group diversity with eligibility. See the [versioned runner instructions](03_EXPERIMENTAL_PROTOCOL.md).
3. **Stage II-F3 (Fresh-seed confirmation, block transfer & low-NFE):** Advance one frozen RCD configuration against `Det, PL15, M3, EGI, TLC`, plus zero-tuning block transfer (`SDAR-8B-Chat-b32`, `LLaDA2.0-mini`, reporting block-index EOS/opportunity rates and lengths near multiples of 32) and **low-NFE ($k \approx 4, 8$)** runs showcasing exact $O(kM)$ scalability. On **B200**, vectorize the suffix DP and scalar root across the batch dimension in `log`-space to avoid row-wise Python loops and GPU–CPU scalar syncs, benchmarking wall-clock ms/step against vectorized $O(M^2)$ pairs.
4. **Prospective Amendment Criteria (Unchanged Guardrails):** Prompt-level paired averaging across fresh seeds (`test` still sealed): positive InfChat `SVP` and `distinct_k_valid` over `Det`, positive `SVP` over `M3` (paired permutation + Holm), positive CovQA `Recall@8` over `Det` with 95% accuracy lower bound $\ge -0.03$ and explicit `Narrow/Mid/Wide` breakdown, `Short32 >= 0.85`, and `Rep4 < 2%`. Failing any criterion leaves `M3 RAC(3,18)` locked.

### 5.4 Interpretation beyond the adoption gate

Run the two supplemental F3 control arms on the same validation seeds (404 and 505) using the frozen candidate's F0 calibration. The default primary grid retains its historical cost. The separate control command adds 16 tasks and the analyzer includes both arms when present. A positive amendment gate concerns method adoption only. A role-specific claim additionally needs measured intervention, overlap diagnostics, consistent fork and within-valid outcomes, and preserved accuracy. Missing controls leave that claim unresolved. Report selection-seed results separately and never treat additional seeds as new prompts.

---

## Appendix A. Supplementary Proofs and Why `SW-VCD` Was Retired

1. **Constrained exposure derivative (`Theorem 3(4)` refinement):** On a regular binding region where $Q^*_\lambda \propto P_\tau e^{-\lambda \bar{R} + \nu(\lambda) A_1}$ satisfies $\mathbb{E}_{Q^*_\lambda}[A_1] = \eta A_*^2$ with $\mathrm{Var}_{Q^*_\lambda}(A_1) > 0$, differentiating $\mathbb{E}_{Q^*_\lambda}[A_1] = \text{const}$ wrt $\lambda$ gives $\nu'(\lambda) = \frac{\mathrm{Cov}_{Q^*}(\bar{R}, A_1)}{\mathrm{Var}_{Q^*}(A_1)}$. Substituting into $\frac{d}{d\lambda}\mathbb{E}_{Q^*_\lambda}[\bar{R}] = -\mathrm{Var}_{Q^*}(\bar{R}) + \nu'(\lambda)\mathrm{Cov}_{Q^*}(\bar{R}, A_1)$ yields the Schur complement $-\mathrm{Var}_{Q^*}(\bar{R}) + \frac{\mathrm{Cov}_{Q^*}(\bar{R}, A_1)^2}{\mathrm{Var}_{Q^*}(A_1)} \le 0$ by Cauchy–Schwarz.
2. **Bounded `CP` vs `PL` total variation ($k=2$):** With $x_i = v_i / \sum_l v_l$ and $S_2 = \sum_l x_l^2$, exact division yields $\frac{P_{\mathrm{PL}}(\{i,j\})}{P_\tau(\{i,j\})} = \frac{1 - S_2}{2}\big(\frac{1}{1-x_i} + \frac{1}{1-x_j}\big)$. Writing $\mathrm{TV} = \frac{1}{2}\mathbb{E}_{P_\tau}[|\rho - 1|]$ and optimizing over $x$ with $\max x_i \le x_{\max}$ yields the tight bound $\frac{1 - \sqrt{1 - x_{\max}}}{1 + \sqrt{1 - x_{\max}}}$ (verified across `400` states).
3. **Timing and opportunity-gap remarks:** Under persistent full opportunity ($A_* = 1$ until first lexical write), iterated conditioning over $n$ steps yields $\Pr(T_{\mathrm{first}} \le n) \ge 1 - (1-\eta)^n$ (`7.76% / 14.92% / 27.62%` at steps `4/8/16` for $\eta=0.02$, vs `18.55% / 33.66% / 55.99%` for $\eta=0.05$; LLaDA M3 archived upper proxy was `7.19% / 16.56% / 28.75%`).
4. **Why `SW-VCD` ([SW_VCD_DRAFT_ARCHIVED.md](SW_VCD_DRAFT_ARCHIVED.md)) was retired:** Three structural flaws defeated `SW-VCD`: (i) **Survival-weighted KL pathology** ($\mathcal{D}_{\mathrm{vis}}$)—by Jensen's inequality, $V_{\mathrm{SW}}(s) = s \log \mathbb{E}_R[e^g] \ge \log \mathbb{E}_R[e^{sg}] = V_{\mathrm{ord}}(s)$, causing `SW-VCD` to tilt unattenuatedly behind near-certain stops (`s -> 0`) and even produce strictly worse $(E[J], E[L], E[F])$ than Ordinary KL at $(4, 0.5, 2)$; (ii) **Top-$p$ $b!$ combinatorial cliff**—grouping `U_b` without $1/b!$ created a `13.19 pp` discontinuity across `c_eos = 1e-6 -> 0`; and (iii) **Power-law $m_i^4$ support trap**—collapsing 4-way/8-way content selection to `1.8%–2.4%` and `0.12%–0.22%`, while `Certified SW-VCD` capped occlusion repair at `<= 0.095%`.

---

## Appendix B. Reproducibility and Pre-Deployment Checklist

Run from the repository root with Python 3 (and NumPy for the optional archived `val_unseen` schedule check):

```sh
python3 docs/v3.4.3_sw_vcd_acl2027/check_rcd_audit.py
```

Measured output of [check_rcd_audit.py](check_rcd_audit.py) (`seed = 20261215`, zero `test_unseen` access):

| Suite | Scope | Max Observed Discrepancy / Result |
| :--- | :--- | :--- |
| Exact DP & Dual Grid | `1,080` configs, `15,060` subsets ($M=1\dots 8, k=1\dots M$, `144` binding) | Subset prob `3.220e-15`; norm `3.442e-15`; constraint `3.442e-15`; `logZ` `7.105e-15`; suffix `2.665e-15`; level-set `1.441e-13`; bracket viol `0` |
| Theorem 2 & 3 Bounds | `400` random states (`9` regular Schur-deriv checks) | `0.000e+00` bound violations (`SymKL 1.776e-15`, `BinKL 1.353e-15`, `SchurDeriv 1.627e-11`) |
| Examples & Tokenizer | Proportional vs squared singularity; additive flip; `4` CP-PL configs; `FMT` predicate | All exact (`prop KL 0.2967` vs `sq KL 0.002046`, `Co`/`Mn` preserved as `LEX`) |
| Archived `val_unseen` | Phase II-C `.npz` schedules (`s101`, `20` CovQA + `20` InfChat) | Dream `(1, 2, ..., 2, 3)` (`100%`), LLaDA `(2, 2, ..., 2)` (`100%`) |

**Before running Stage II-F on B200:**
- Verify explicit `logits[..., mask_token_id] = -inf` at Dream and LLaDA full-canvas sampling call sites (`A1`).
- Freeze the 4-tier tokenizer lookup table (`MASK/STOP/FMT/LEX`), tokenizer revision, and Unicode version per model; log unmapped/ambiguous mass separately.
- Enforce `split_manifest.json` allowlist pre-filtering before any dataset load (`0/145 test_unseen`, `0/30 short_test_30`).
- Benchmark batched GPU `RCD` wall-clock ms/step against vectorized $O(M^2)$ pairs on B200 (`bf16`).
