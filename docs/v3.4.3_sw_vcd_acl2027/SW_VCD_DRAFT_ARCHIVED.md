# Which Answers Remain Reachable? Survival-Weighted Variational Visible-Commitment Decoding (SW-VCD)

**Stage II-F research draft · 15 December 2026 · proposed method and validation protocol**

A masked diffusion decoder can commit a stop token before it has written the answer to its left. This can hide existing content, remove opportunities to write content to the right, and change what the model predicts at the remaining masks. SW-VCD selects positions before drawing tokens. It rewards visible content, subtracts the value of previously visible tokens that a stop would hide, and charges for expected occlusion. We measure changes in subsequent predictions separately on the next scheduled forward.

**Decision under study.** Compare a bounded Gini score, which recovers the gain term of M3 RAC, with Shannon surprisal. Both variants share an exact one-step Bellman solver. Neither has a demonstrated downstream advantage. The solver uses the scheduled logits and costs $O(k_t M_t)$ per nonempty step after token statistics are available. Its entropy guarantee concerns displayed token prefixes. Accuracy and semantic coverage require independent evaluation.

**Evidence status.** The [Stage II-E freeze](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) retains **M3 RAC(3,18)** for Phase C. Sections 2 and 7 separate historical results from proposed tests. [The audit](SW_VCD_AUDIT.md) refers to the earlier 631-line draft. [The reproducibility script](check_sw_vcd_audit.py) checks finite examples and archived validation data. This revision does not amend the freeze or authorize access to either sealed split.

## 1. Preliminaries, Notation, and Irreversible dLLM Decoding

### 1.1 Notation Summary

| Symbol | Meaning |
|---|---|
| $q,z_t,H_t,\mathcal F_t$ | Fixed prompt, canvas, history before step $t$, and $\sigma(H_t)$. History includes earlier writes, block, schedule and stored token scores. |
| $L,T,K$ | Canvas length, scheduled forwards and independent draws per prompt. CoverageQA and Short32 use $(64,32)$ for $(L,T)$, InfChat uses $(128,64)$. |
| $\mathcal M_t,M_t,k_t,\mathcal S_t$ | Eligible masks, their count, scheduled write count and all subsets of size $k_t$. Write $M=M_t$, $k=k_t$ locally. |
| $\mathcal V,D,B_t,\mathcal O_t$ | Vocabulary excluding MASK, stop IDs, first committed stop or $L$, and committed positions strictly before it. |
| $r_i,s_i,p_i$ | Ranking, pre-nucleus sampling and actual post-nucleus sampling laws at slot $i$. |
| $m_i,\rho_i,e_i,c_i$ | Ranking mode probability, modal cost, stop probability and non-stop probability. |
| $s_i(S),\Lambda_i,L(S),D_t$ | Survival up to slot $i$, non-stop mass to its right before the boundary, immediate expected occlusion and total current non-stop mass. |
| $\psi,d_j^\psi,h_i^\psi,W_i^\psi,P_t^\psi,J_\psi$ | Score function, stored score, expected new score before prefix survival, score at risk to the right, retained sum and its expected change. |
| $S_{\mathrm{det}}(H_t),F(S),R_\beta,Q^\circ$ | Deterministic comparator at the current state, modal cost, reference subset law and Bellman policy. Use $S_{\mathrm{det}}$ (S0 in pseudocode) for the comparator when the history is understood. |

### 1.2 Absorbing-State Canvas and Prefix Truncation

Condition throughout on a fixed prompt $q$. All logarithms are natural ($\log = \ln$, information measured in nats unless bits are specified). Canvas positions are indexed $0, \dots, L-1$. Denoising proceeds irreversibly from $z_0 = \mathtt{MASK}^L$ to a completely unmasked $z_T$ over $T$ scheduled steps, where each step writes $k_t = |S_t|$ previously masked slots once and never overwrites or remasks committed tokens, and the prescribed schedule satisfies $\sum_{t=0}^{T-1} k_t = L$. Assume $0\le k_t\le M_t$, $\mathcal S_t=\{S\subseteq\mathcal M_t:|S|=k_t\}$, and $D\subseteq\mathcal V$. All eligible slots have at least one finite non-mask logit.

At step $t$, define the absorbing boundary $B_t$, committed visible prefix set $\mathcal{O}_t$, and displayed prefix map $\Phi$:

$$
B_t \triangleq \min(\{i \in \{0,\dots,L-1\} : z_{t,i} \in D\} \cup \{L\}), \qquad \mathcal{O}_t \triangleq \{j < B_t : z_{t,j} \ne \mathtt{MASK}\}, \qquad \Phi(z_T) \triangleq z_T[0 : B_T].
$$

Because commitments are irreversible, the boundary is monotonically non-increasing along every trajectory:

$$
B_{t+1} = \min\!\big(B_t,\, \min(\{i \in S_t : Y_{t,i} \in D\} \cup \{L\})\big) \le B_t.
$$

Positions $j \ge B_t$ can never enter the final displayed prefix $\Phi(z_T)$, though their committed tokens remain on the canvas $z_t$ and continue to condition bidirectional model logits at future steps. Detokenizers, whitespace strippers, and downstream answer matchers act strictly on $\Phi(z_T)$ as a separate external map. For whole-canvas architectures (`Dream-7B`, `LLaDA-8B`), $\mathcal{M}_t = \{i : z_{t,i} = \mathtt{MASK}\}$. For monotone fixed-block architectures (`LLaDA2.0-mini`, `SDAR-8B`), eligible positions are clipped to the active block (§6, Proposition 5).

### 1.3 Ranking Law, Actual Sampling Law, and Post-Nucleus Saturation

At step $t$, let $\ell_i \in (\mathbb{R} \cup \{-\infty\})^{|\mathcal{V}|}$ denote the aligned model logits at eligible slot $i \in \mathcal{M}_t$ after fixed vocabulary masks, assuming at least one finite logit per slot, positive temperatures $T_{\mathrm{rank}}, T_{\mathrm{sample}} > 0$, and deterministic tie-breaking conventions. Define the ranking law $r_i$, pre-nucleus sampling law $s_i$, and **actual** post-nucleus sampling law $p_i$:

$$
r_i = \operatorname{softmax}\!\left(\frac{\ell_i}{T_{\mathrm{rank}}}\right), \qquad s_i = \operatorname{softmax}\!\left(\frac{\ell_i}{T_{\mathrm{sample}}}\right), \qquad p_i(v) = \frac{s_i(v)\,\mathbf{1}\{v \in N_i\}}{s_i(N_i)},
$$

where $N_i \subseteq \mathcal{V}$ is the actual support retained by the sampler (top-$p$ nucleus, or the single-token support under an explicitly specified greedy rule). Set the ranking-law mode and min-entropy:

$$
m_i \triangleq \max_{v \in \mathcal{V}} r_i(v), \qquad \rho_i \triangleq -\log m_i = H_\infty(r_i) \ge 0.
$$

The ranking cost $\rho_i$ measures concentration under $T_{\mathrm{rank}}$. Correctness and the probability of the eventual token are separate quantities. For each $v\notin D$ set

$$
e_i=p_i(D),\qquad c_i=1-e_i,\qquad p_i^C(v)=p_i(v)/c_i\quad(c_i>0).
$$

Set $h_i^\psi=0$ when $c_i=0$ and never evaluate $p_i^C$ there. Throughout, content means any non-stop token, including whitespace. Section 4 distinguishes the lexical diagnostic from this probabilistic definition.

> **Post-Nucleus Identity vs. Saturation.** Every probabilistic identity for step-$t$ outcomes must use the **post-nucleus** distribution $p_i$, while logging pre-nucleus $s_i(D)$ and $r_i$ separately. Inspecting [llada_sampler.py](../../src/llada_sampler.py) confirms standard top-$p$ truncation shifts the strict cumulative $> p$ mask right by one token to preserve support. For a unique leading stop token, $s_i(\mathrm{EOS}) > 0.95$ guarantees $e_i = 1$ ($c_i = 0$) at `top_p = 0.95` (while equality can retain the next token). More generally, if $a$ is the untempered probability of a leading stop at $T_{\mathrm{sample}} = 0.6$, write $\tau=T_{\mathrm{sample}}$. Concentrating all residual mass $1-a$ on a single rival gives the sufficient saturation bound:
>
> $$
> \frac{a^{1/\tau}}{a^{1/\tau} + (1-a)^{1/\tau}} > 0.95 \iff a > \frac{19^{0.6}}{1 + 19^{0.6}} \approx 0.85404.
> $$
>
> Selecting a saturated stop at $i$ now bounds the final length by $i$. Delaying it can still affect earlier predictions. Generating content at $i$ requires later restoration of non-stop support. Persistent saturation at position 0 forces an empty prefix.

### 1.4 Operational Reverse Kernel and the Identity-Blind (`Strict TPP`) Class

At step $t$, conditional on $\mathcal{F}_t = \sigma(H_t)$, the operational reverse transition draws candidate tokens $Y_t = (Y_{t,i})_{i \in \mathcal{M}_t} \sim \prod_{i \in \mathcal{M}_t} p_i$, draws subset $S_t \sim Q_t(\cdot \mid H_t, Y_t)$ over $\mathcal{S}_t$, and updates $z_{t+1} = z_t[S_t \leftarrow Y_{t, S_t}]$:

$$
K_t(z' \mid H_t) = \sum_{S \in \mathcal{S}_t} \sum_{y \in \mathcal{V}^{M}} Q_t(S \mid H_t, y) \left(\prod_{i \in \mathcal{M}_t} p_i(y_i)\right) \mathbf{1}\{z' = z_t[S \leftarrow y_S]\}.
$$

**Definition 1.1 (Identity-Blind / `Strict TPP` Class).** A commitment policy $Q_t$ belongs to the **identity-blind class** at step $t$ iff $S_t \perp Y_t \mid \mathcal{F}_t$, i.e., $Q_t(S \mid H_t, y) = Q_t(S \mid H_t)$ for all $y \in \operatorname{supp}(\prod_i p_i)$. This independence is sufficient to draw the subset first and then use the unchanged product law on its slots. The deterministic Strict TPP comparator chooses the $k_t$ smallest $\rho_i$ under a fixed total tie order. Use ascending absolute slot index as the tie key for new comparisons and record deviations in legacy runs.

## 2. Evidence and hypotheses

### 2.1 What the archived runs establish

Closed Stage I empirical findings (`§4.1–§4.3` of [MANUSCRIPT_V3.4.2_DRAFT.md](MANUSCRIPT_V3.4.2_DRAFT.md)) establish three phenomena across 56 Native BF16 runs and Matched-State Replay:

1. **Pre-alignment reachability deficit.** Base dLLMs lose `51.8%–60.5%` of valid factual answer groups compared to temperature-matched AR counterparts (`17 vs. 43`, $p_{\mathrm{holm}} = 0.0084$ at $T=0.6$ and `27 vs. 56`, $p_{\mathrm{holm}} = 0.0091$ at $T=1.0$).
2. **Premature stopping beyond slot 0.** EOSER reduced the fraction of short outputs (`65.0% -> 30.6%` `Dream`, `68.1% -> 21.2%` `LLaDA`) with elevated `Rep4` (`6.43%` `Dream`), `Short32` failure (`0.792 < 0.85`), and factual contraction (`LLaDA T=1.0: 30 -> 23`, $p_{\mathrm{raw}} = 0.0169$). The `No-Pos0` controls show that vetoing EOS at position 0 leaves `Clean%` (`0.831`, `0.794`), `SVP`, and `valid`-filtered idea diversity unchanged while `<eos>` commits at `pos >= 1` (`earliest_eos = 1.00–1.30`).
3. **Selection and order.** The [Stage I factorial](MANUSCRIPT_V3.4.2_DRAFT.md#L162) reports stop budget shares of 0.941–0.994 in the LLaDA cells. The measured stop displacement of 0.815–0.879 exceeds content displacement of 0.015–0.077. This motivates a separate analysis of stop slots. A stop swap can still affect later logits.

**Matched-state replay.** The following ratios use counts from [Dream](../../results/stage1_premethod/matched_state_replay/matched_state_replay_dream.json) and [LLaDA](../../results/stage1_premethod/matched_state_replay/matched_state_replay_llada.json). A, B, C and D count accepted non-stop candidates with sampled-token probability at most 0.3 under LCR Det, LCR PL20, Strict Det and Strict PL20 respectively. Each row has a shared denominator.

| Model and task | Candidates | A / B / C / D | D/A | C/A | D/B |
|---|---:|---:|---:|---:|---:|
| Dream CoverageQA | 143028 | 46 / 791 / 524 / 2958 | 64.30× | 11.39× | 3.74× |
| Dream InfChat | 818429 | 227 / 2906 / 1863 / 7717 | 34.00× | 8.21× | 2.66× |
| LLaDA CoverageQA | 13127 | 5 / 31 / 22 / 233 | 46.60× | 4.40× | 7.52× |
| LLaDA InfChat | 1116196 | 147 / 5746 / 2876 / 12817 | 87.19× | 19.56× | 2.23× |

D/A changes both ranking and order. Dividing rounded rates in the earlier Table 4b distorted this range. C/A and D/B hold order settings fixed, although [the replay](../../src/matched_state_replay.py#L115) still switches from post-nucleus LCR scores to pre-nucleus Strict scores. The pooled ratios weight prompts by candidate counts. H1 below uses paired prompt averages. The archived three-bin content KL pools slots and states and cannot identify within-slot bias.

**Phase II evidence.** [II-A](../../results/stage2_phase2a/PHASE2A_REPORT.md#L174) captured a single low-risk continuation fork. Content entropy correlated with accuracy changes in opposite directions on Dream and LLaDA (+0.685 and −0.470). That result cautions against using entropy to route prompts by inferred answer support. It leaves the value of an entropy reward open. [II-B2](../../results/stage2_phase2b2/PHASE2B2_REPORT.md#L27) reported 30 versus 23 groups on LLaDA CoverageQA for two PL15 sampling implementations at one seed. This motivates matched sampling controls.

The following exploratory tables summarize archived validation predictions and telemetry from [II-C](../../results/stage2_phase2c/PHASE2C_REPORT.md) and [II-D](../../results/stage2_phase2d/PHASE2D_REPORT.md). The [analysis](../../scripts/analyze_phase2c.py) uses the [CoverageQA matcher](../../src/metrics/knowledge.py). Seed 42 was used for selection. Seeds 101 and 202 were replication seeds for M3 and have since informed this draft.

**Table 1a. Reconciled `CoverageQA val_unseen` Stratification by Gold Support Size $G_q$ (`K=8`, `3` seeds `42,101,202`, `EGI`/`TLC` `s101`)**

| Model & Arm                    | $G_q \le 5$ Hits (`narrow`) | $6 \le G_q \le 15$ Hits (`mid`) | $G_q > 15$ Hits (`wide`) | `Wide` Groups / Seed | `Mid` Hits (`038 / 090 / 144`) |
| :----------------------------- | :-----------------------------: | :---------------------------------: | :--------------------------: | :--------------------: | :--------------------------------: |
| `Dream Det` (`b0_det`)     |            `24/72`            |              `50/72`              |         `203/336`         |       `17.33`       |          `24 / 24 / 2`          |
| `Dream Pair PL15`            |            `25/72`            |              `48/72`              |         `217/336`         |       `24.67`       |          `24 / 23 / 1`          |
| `Dream M3 RAC(3,18)`         |            `24/72`            |              `49/72`              |         `219/336`         |       `24.33`       |          `24 / 23 / 2`          |
| `LLaDA Det` (`b0_det`)     |            `25/72`            |              `69/72`              |         `216/336`         |       `17.67`       |          `21 / 24 / 24`          |
| `LLaDA Pair PL15`            |            `24/72`            |              `68/72`              |         `209/336`         |       `20.33`       |          `24 / 20 / 24`          |
| `LLaDA M3 RAC(3,18)`         |            `24/72`            |              `65/72`              |         `209/336`         |       `22.00`       |          `23 / 20 / 22`          |
| `Dream EGI / TLC` (`s101`) |       `8/24` / `8/24`       |        `17/24` / `13/24`        |   `62/112` / `74/112`   |    `20` / `32`    |       `8/8/1` vs `8/5/0`       |
| `LLaDA EGI / TLC` (`s101`) |       `8/24` / `8/24`       |        `12/24` / `21/24`        |   `53/112` / `63/112`   |    `18` / `22`    |       `7/2/3` vs `7/6/8`       |

Each of the narrow and mid strata has only three prompts. LLaDA M3 loses seven wide hits and four mid hits relative to Det. Dream gains sixteen wide hits. For LLaDA prompt `covqa_090`, four unmatched “Serena” draws in both PL15 and M3 have the first stop at position 1. The recorded write steps for positions (0,1,2) were (11,31,2), (17,32,6), (15,32,2) and (14,18,6). Position 2 received EOS before position 0 was written. These observations motivate a neighbor intervention and do not establish causality. For seeds 101 and 202, the lower 95% confidence limits for M3 minus Det accuracy were −0.0563 on Dream and −0.0906 on LLaDA. Neither clears −0.03.

**Table 1b. Reconciled `INFINITY-CHAT100 val_unseen` Masked-Exposure & Outcome Forensics (`Pair PL15 -> M3`)**

| Model (`N` draws)                   | Cumulative Masked Occl. Mass |    Committed `OcclRaw` (`OcclLex`)    | Substantive ↑ | Tiny (`<3w` stripped) ↓ | Spurious Refusal ↓ |
| :------------------------------------ | :--------------------------: | :---------------------------------------: | :------------: | :------------------------: | :-----------------: |
| `Dream` (`480`, 3 seeds)          |   `1539.312 -> 737.947`   |          `1 -> 0` (`1 -> 0`)          | `403 -> 438` |        `63 -> 41`        |     `14 -> 1`     |
| `LLaDA` (`480`, 3 seeds)          |    `647.129 -> 489.379`    |          `0 -> 2` (`0 -> 2`)          | `441 -> 459` |        `38 -> 21`        |     `1 -> 0`     |
| `SDAR-8B` (`160`, `s101`)       |    `123.406 -> 73.352`    | `74 -> 95` (`10 -> 0`) | `152 -> 157` |         `7 -> 2`         |     `1 -> 1`     |
| `LLaDA2.0-mini` (`160`, `s101`) |     `66.842 -> 35.573`     |          `1 -> 0` (`1 -> 0`)          | `160 -> 160` |         `0 -> 0`         |     `0 -> 0`     |

LLaDA raw stripped empties fell from 2 to 1 of 480. A zero-width space (`U+200B`) at slot 0 followed by EOS at slot 1 fell from 18 to 5 cases. The original 18 split evenly between EOS-first and content-first writes. Normalized empties fell from 20 to 6. Excluding `infchat_019` left 25 versus 7 non-substantive draws. On SDAR, all 95 M3 occluded tokens were newline ID 198 immediately following `<|im_end|>`. Lexical occlusions fell from 10 to 0. Pooling all three LLaDA seeds gives a +0.0219 SVP difference versus Pair PL15, including the selection seed.

The historical masked column excludes simultaneous writes (§4). [II-C](../../results/stage2_phase2c/PHASE2C_REPORT.md#L7) reports M3 minus pair PL15 on seeds 101 and 202. Clean improved by 6.25 and 4.06 percentage points on Dream and LLaDA. The corresponding SVP differences were +0.0122 [−0.0091, +0.0330] and +0.0146 [−0.0033, +0.0325]. The seed-101 additive ablation removed survival from the gain only. Its absolute SVP differences from joint M3 were at most 0.0006. One seed cannot establish equivalence.

**Exploratory CoverageQA pair diagnostic.** For a prompt, $p_g$ is the probability of matching group $g$, $a=\sum_g p_g$ and $C_2=\sum_g p_g^2$. The probability of two correct draws from different groups is $a^2-C_2$. With $n_g$ hits per group and $n=\sum_g n_g$, count ordered pairs to obtain the unbiased estimator $(n^2-\sum_g n_g^2)/(K(K-1))$ for $K\ge2$. Each cell below counts unordered pairs within an eight-draw prompt and seed, across 20 prompts and seeds 101 and 202.

| Model | Det | Pair PL15 | M3 | M3 minus Pair PL15, percentage points [95% CI] |
|---|---:|---:|---:|---:|
| Dream | 118/1120 | 213/1120 | 209/1120 | −0.36 [−4.11, +2.95] |
| LLaDA | 128/1120 | 153/1120 | 175/1120 | +1.96 [−0.18, +4.46] |

The [script](check_sw_vcd_audit.py) averages seeds within each prompt and resamples 20 paired prompts 10,000 times for percentile intervals. These post hoc intervals have no multiplicity adjustment. On LLaDA, jointly correct pairs fell from 643 to 628 while correct same-group pairs fell from 490 to 453. Report both components alongside Recall@8.

### 2.2 Relation to Prior Theoretical Work

Recent 2025–2026 discrete diffusion theory isolates distinct ingredients of decoding error:

- **Sampler-induced token bias & conditional consistency (`FFS`, Che et al., 2026, `arXiv:2610.24795`):** Lemma 1 and Proposition 1 establish acceptance-odds token distortion and sequential order invariance under consistent conditionals.
- **Order sensitivity vs. parallel total correlation (Zhang et al., 2026, `arXiv:2602.00286`):** Decomposes trajectory KL into order sensitivity under model error and factorized parallelization bias (total correlation).
- **Confidence filtering & decoupled temperatures (`LCR/TPP/EGI`, Jeon et al., 2026, `arXiv:2609.34509`, and `TLC`, Olausson et al., 2026, `arXiv:2604.09921`):** Separate sampled-token filtering from position ranking and introduce position-selection temperatures.

Theorems 1–2 provide context for the selection problem. M3 already computes the survival-weighted loss numerator for pairs. Sections 4–6 develop the retained-score drift, separate immediate occlusion from changes in remaining predictions, and solve the regularized selection problem for arbitrary scheduled subset sizes. These are the technical claims to evaluate.

### 2.3 Falsifiable hypotheses

H1–H4 correspond to hypotheses A1–A4 in the earlier draft. We reserve the A labels for experimental arms in §7.

- **H1. Selection.** LCR induces positive mean within-slot total variation at positive-inclusion slots. Switching to identity-blind ranking increases non-stop tail acceptance at matched ranking support, temperature and order. Estimate both effects separately, averaging within prompt first.
- **H2. Stopping.** At comparable modal cost, write count and old-token exposure, a lower masked exposure reduces normalized empty outputs or blinded premature stops on InfChat. Measure changes in neighboring predictions even at equal immediate loss. Preserve strata with no comparable actions as unidentified.
- **H3. Order.** On stop-heavy states, stop displacement exceeds content displacement. Separately test whether changing the identity-blind order changes the distribution of answer groups, including invalid outputs, at fixed sampling settings.
- **H4. Transfer.** At matched scheduled forwards, a candidate improves valid diversity over deterministic Strict TPP, preserves factual accuracy, and adds value over M3 under §7. Test guardrails separately for each architecture.

A confidence interval spanning zero leaves a directional benefit unresolved. A precise effect in the opposite direction contradicts it. Failure to meet an adoption threshold blocks a method change even when the underlying effect remains uncertain.

## 3. Fundamental Theoretical Limits of Irreversible Decoding (Theorems 1–2)

### Theorem 1 (Conditional Selection Bias and Identity-Blind Unbiasedness)

Fix step $t$ and history $H_t$ ($\mathcal{F}_t = \sigma(H_t)$). For any slot $i \in \mathcal{M}_t$ and supported token $v$ ($p_i(v) > 0$), define the token-conditional acceptance probability $a_i(v) \triangleq \Pr(i \in S_t \mid Y_{t,i} = v, H_t)$ and marginal inclusion probability $\pi_i \triangleq \sum_{v \in \mathcal{V}} p_i(v) a_i(v)$. Whenever $\pi_i > 0$, the realized committed token distribution satisfies

$$
p_{\mathrm{commit}}(v \mid i, H_t) = \frac{p_i(v)\, a_i(v)}{\pi_i}, \qquad D_{\mathrm{KL}}\!\big(p_{\mathrm{commit}}(\cdot \mid i, H_t) \,\Vert\, p_i\big) = \sum_{v \in \operatorname{supp}(p_i)} p_i(v) \frac{a_i(v)}{\pi_i} \log \frac{a_i(v)}{\pi_i}.
$$

Consequently:

1. $p_{\mathrm{commit}}(\cdot \mid i, H_t) = p_i$ iff acceptance is constant on support ($a_i(v) = \pi_i$ for all $v \in \operatorname{supp}(p_i)$), and $D_{\mathrm{KL}} > 0$ iff $a_i(\cdot)$ varies on $\operatorname{supp}(p_i)$.
2. **Identity-blindness** ($S_t \perp Y_t \mid \mathcal{F}_t$) is *sufficient* for $p_{\mathrm{commit}} = p_i$ on every $\pi_i > 0$ slot, and additionally preserves the entire joint product law $\Pr(Y_{t,S} = y_S \mid S_t = S, H_t) = \prod_{i \in S} p_i(y_i)$. Conversely, marginal unbiasedness across individual slots is *insufficient* for identity-blindness or joint-product preservation.
3. For `LCR` or token-gated `EOSER` with fixed tie priority and competitor scores independent of $Y_{t,i}$, if two supported tokens $v_+, v_- \in \operatorname{supp}(p_i)$ induce distinct scores $\text{score}(v_+) > \text{score}(v_-)$ with positive probability of bracketed competitor cutoff, then $a_i(v_+) > a_i(v_-)$ and $D_{\mathrm{KL}}(p_{\mathrm{commit}} \Vert p_i) > 0$.

**Proof.** Bayes' rule gives the displayed ratio. Strict convexity of $u\log u$ with $0\log 0=0$ and $\mathbb E_{p_i}[a_i/\pi_i]=1$ gives the equality condition. Independence of the action and the candidate vector preserves the product law conditional on any selected subset of positive probability.

For the converse, take independent fair bits. With two bits and one write, choose slot 1 when the bits agree and slot 2 otherwise. Each slot has acceptance $1/2$ for either value even though the choice reads the bits. With three bits and two writes, choose $\{1,2\}$ when $Y_1=Y_2$ and $\{1,3\}$ otherwise. The marginal acceptance probabilities are $1,1/2,1/2$ regardless of each slot's own bit. Conditional on selecting $\{1,2\}$ the bits agree surely. Over both actions, agreement has probability $1/2+(1/2)(1/2)=3/4$.

For the cutoff statement, couple both candidate values to the same competing scores and tie randomness. Under a monotone top-$k$ rule the higher score never loses inclusion relative to the lower one. The difference in acceptance is the probability that only the higher score clears the cutoff, positive by hypothesis. $\square$

### Theorem 2 (Adaptive Order Invariance and Pathwise Total-Correlation Error)

1. **Invariance under exact conditional sampling.** Let $P$ be any coherent joint law on complete canvases $\mathcal{V}^L$. Suppose at every reachable history $H_t$, selector $Q_t$ uses only revealed canvas entries and independent randomness, and the token draw for $S_t$ equals the exact conditional joint $P(X_{S_t} \mid X_{\mathrm{revealed}})$. Then **every** exhaustive adaptive schedule $Q$ induces the exact terminal canvas law $P$ and displayed prefix law $\Phi_\# P$. A singleton needs only its exact conditional marginal. At a given history and action, the product of oracle marginals equals the oracle joint kernel if and only if the selected tokens are conditionally independent. This last condition applies to kernel equality.
2. **Trajectory KL decomposition.** Use the same deterministic history construction (including scores) and a common adaptive identity-blind selector $Q$ fixed on trajectories $\tau = (S_t,Y_{t,S_t})_{t=0}^{T-1}$ under an oracle sequential/joint reference $\mathbb{P}$ (drawing $Y_{S_t} \sim P_{S_t} \triangleq P(\cdot \mid H_t)$) and a factorized dLLM product decoder $\mathbb{Q}$ (drawing $Y_{S_t} \sim \prod_{i \in S_t} p_i(\cdot \mid H_t)$). On oracle-supported histories,

$$
D_{\mathrm{KL}}(\mathbb{P} \Vert \mathbb{Q}) = \sum_{t=0}^{T-1} \mathbb{E}_{\mathbb{P}}\!\left[ \underbrace{D_{\mathrm{KL}}\!\left(P_{S_t} \,\Big\Vert\, \prod_{i \in S_t} P_i\right)}_{\text{Conditional Total Correlation (Parallel Error)}} + \sum_{i \in S_t} \underbrace{D_{\mathrm{KL}}(P_i \Vert p_i)}_{\text{Marginal Model Error}} \right],
$$

and $D_{\mathrm{KL}}(\Phi_\# \mathbb{P} \Vert \Phi_\# \mathbb{Q}) \le D_{\mathrm{KL}}(\mathbb{P} \Vert \mathbb{Q})$.

**Proof.** For (1), sample a single oracle sequence $X \sim P$ offline and reveal $X_{S_t}$ dynamically along $Q_t$. Conditioning on revealed entries $(S_{<t}, X_{S_{<t}})$, the likelihood of any action history depends solely on revealed tokens and external selector randomness, hence is constant across completions $X$ consistent with $X_{\mathrm{revealed}}$. Bayes' rule yields posterior $P(X_{\mathrm{unrevealed}} \mid X_{\mathrm{revealed}})$, so induction reveals the entire canvas with law $P$, and pushing forward through deterministic $\Phi$ gives $\Phi_\# P$. For (2), because both $\mathbb{P}$ and $\mathbb{Q}$ share the identical selector kernel $Q_t(S_t \mid H_t)$, the action factors $\log Q_t(S_t \mid H_t)$ cancel identically in $\log(\mathbb{P}(\tau)/\mathbb{Q}(\tau))$. At each step $t$, insert $\prod_{i \in S_t} P_i(Y_i \mid H_t)$ inside the token ratio:

$$
\mathbb{E}_{P_{S_t}}\!\left[\log \frac{P_{S_t}(Y_{S_t})}{\prod_{i \in S_t} p_i(Y_i)}\right] = \mathbb{E}_{P_{S_t}}\!\left[\log \frac{P_{S_t}(Y_{S_t})}{\prod_{i \in S_t} P_i(Y_i)}\right] + \sum_{i \in S_t} \mathbb{E}_{P_i}\!\left[\log \frac{P_i(Y_i)}{p_i(Y_i)}\right].
$$

The data-processing inequality applied to the map from a trajectory to its displayed prefix completes the proof. $\square$

The equality holds in the extended reals. A finite KL requires the decoder to give positive probability to every oracle-supported token at reached histories. Nucleus truncation can violate this condition. For such histories define the common action rule independently of whether the decoder itself can reach them, using a fixed extension for otherwise undefined scores.

**Order effects without marginal error.** Let $X_1=X_2$ be a fair bit and $X_3$ an independent fair bit. Writing $\{1,2\}$ in parallel from exact marginals produces unequal bits with probability $1/2$, giving oracle-to-decoder KL $\log 2$ after slot 3 is filled. Writing $\{1,3\}$ together, then slot 2 conditional on slot 1, gives KL zero. The schedules have identical write budgets and different terminal laws without any stop token.

## 4. Immediate occlusion and retained scores

Fix the current history and full canvas. Write $B=B_t$. For $j<B$, let $\tilde c_j$ be 1 on $\mathcal O_t$ and $c_j$ on masks. Define

$$
D_t=\sum_{j<B}\tilde c_j,\qquad
\Lambda_i=\sum_{i<j<B}\tilde c_j,\qquad
s_i(S)=\prod_{m\in S:\,m<i} c_m,\qquad \prod_{\varnothing}=1.
$$

$D_t$ is a current prediction of non-stop mass. The survival $s_i(S)$ accounts only for earlier positions in the same action. The sampling distribution $s_i(v)$ in §1.3 has a token argument instead.

### 4.1 Choosing a score

Fix a function $\psi$ across a trajectory with $0\le\psi(x)\le-\log x$ for $0<x\le1$. At the write time $t(j)$ of a non-stop token define its stored score $d_j^\psi$ using that step's distribution. For a current mask define its expected score $h_i^\psi$.

$$
d_j^\psi=\psi\!\left(p^C_{t(j),j}(Y_{t(j),j})\right),\qquad
h_i^\psi=c_i\sum_{v\in\operatorname{supp}(p_i^C)}p_i^C(v)\psi(p_i^C(v)).
$$

Use the zero convention of §1.3 for a certain stop. The retained potential and suffix score are

$$
P_t^\psi=\sum_{j\in\mathcal O_t}d_j^\psi,\qquad
W_i^\psi=\sum_{j\in\mathcal O_t:\,j>i}d_j^\psi.
$$

| Variant | Score $\psi(x)$ | Expected gain before prefix survival | Reason to test |
|---|---|---|---|
| SW-VCD Gini | $1-x$ | $c_i(1-\sum_v p_i^C(v)^2)$ | Recovers the gain in M3 and caps each old token's influence at one. |
| SW-VCD Shannon | $-\log x$ | $c_iH(p_i^C)$ in nats | Retains sensitivity to low-probability content. A rare erroneous token may receive a large score. |

The inequality $1-x\le-\log x$ places both choices in the same family. Gini can be less sensitive to tail diversity. Neither score identifies truthful, substantive or semantically distinct content. Fix $\psi$ before generating, and use the same score for new and evicted tokens. We abbreviate $h_i^\psi,W_i^\psi,d_j^\psi,P_t^\psi,J_\psi$ as $h_i,W_i,d_j,P_t,J$ when the variant is fixed.

### Theorem 3. One-step loss and potential drift

Under any identity-blind action $S \in \mathcal{S}_t$ and factorized post-nucleus token law $\prod_{i \in S} p_i$:

1. **Boundary and expected occlusion.** The new boundary $B' = B_{t+1}$ satisfies $\Pr(B' = i \mid H_t, S) = s_i(S) e_i$ for each $i \in S$ with $i < B$, and $\Pr(B' = B \mid H_t, S) = \prod_{i \in S : i < B} c_i$. Writing $L(S) \triangleq \mathbb{E}[\sum_{B' < j < B} \tilde{c}_j \mid H_t, S]$ for the expected current non-stop mass strictly between $B'$ and $B$ (excluding the boundary slot $B'$ itself), we have the exact algebraic identities

$$
L(S) = \sum_{i \in S : i < B} s_i(S)\, e_i\, \Lambda_i = \sum_{j < B} \tilde{c}_j \big[1 - s_j(S)\big].
$$

2. **Additive approximation.** Defining the additive first-order upper bound $\bar{L}(S) \triangleq \sum_{i \in S : i < B} e_i \Lambda_i$,

$$
0 \le \bar{L}(S) - L(S) = \sum_{i \in S : i < B} \big(1 - s_i(S)\big) e_i \Lambda_i \le \sum_{\substack{m < i < B \\ m,i \in S}} e_m e_i \Lambda_i \le \frac{1}{2}\Lambda_{\max}\!\left[\left(\sum_{i \in S : i < B} e_i\right)^2 - \sum_{i \in S : i < B} e_i^2\right],
$$

where $\Lambda_{\max} \triangleq \max_{i \in S : i < B} \Lambda_i$ ($\max \varnothing = 0$). Equality $L(S) = \bar{L}(S)$ holds iff no slot with $e_i \Lambda_i > 0$ has an earlier selected slot $m < i$ with $e_m > 0$. For two selected pre-boundary slots $i<j$, the gap equals $e_i e_j\Lambda_j$. The last bound can be loose when $\Lambda_i>\Lambda_j$. For example two hazards of $1/2$ followed by one old token give gap 0.25 and final bound 0.375. With $k$ certain stops followed by one content token, $L=1$ and $\bar L=k$.

3. **Zero loss and trajectory bound.** $L(S) = 0$ iff every $i \in S$ with $i < B$ satisfies $e_i \Lambda_i = 0$. Hence a zero-loss action exists iff at least $k_t$ slots in $\mathcal{M}_t$ satisfy $(i \ge B) \lor (e_i \Lambda_i = 0)$. Replacing $\tilde{c}_j$ with $\mathbf{1}\{j \in \mathcal{O}_t\}$ gives the analogous old-token occlusion $L_{\mathrm{old}}(S)$, and across a full trajectory of length $T$,

$$
\Pr\!\big(\exists\, t < T : \mathcal{O}_t \not\subseteq [0, B_{t+1}) \mid q\big) \le \sum_{t=0}^{T-1} \mathbb{E}\!\big[L_{\mathrm{old}}(S_t) \mid q\big].
$$

4. **Retained score.** Write $G_\psi(S)$ for new visible gain and $E_\psi(S)$ for the expected score of old tokens evicted from the visible prefix.

$$
\begin{aligned}
G_\psi(S)&=\sum_{i\in S:\,i<B}s_i(S)h_i^\psi, &
E_\psi(S)&=\sum_{i\in S:\,i<B}s_i(S)e_iW_i^\psi,\\
J_\psi(S)&=G_\psi(S)-E_\psi(S)
=\mathbb E[P_{t+1}^\psi-P_t^\psi\mid H_t,S],\\
g_i^\psi&=\alpha(h_i^\psi-e_i W_i^\psi)-\lambda e_i\Lambda_i\quad(i<B), &
\alpha J_\psi(S)-\lambda L(S)&=\sum_{i\in S:\,i<B}s_i(S)g_i^\psi .
\end{aligned}
$$

Set $g_i^\psi=0$ for $i\ge B$. The same $\alpha$ multiplies both parts of $J_\psi$.

**Proof.**

1. The first selected stop before $B$ occurs at $i$ exactly when all preceding selected slots survive and slot $i$ stops. Factorized sampling gives $s_i(S)e_i$. The remaining probability is the product of all pre-boundary survival factors. On this event the lost current mass to the right is $\Lambda_i$. Alternatively, a position $j<B$ lies strictly beyond the new boundary if any selected position before it stops, with probability $1-s_j(S)$. These two counts give the two expressions for $L$. A simultaneously written slot to the right has expected non-stop contribution $c_j$ by conditional independence.
2. Subtraction gives the exact gap. Apply $1-s_i(S)\le\sum_{m\in S:m<i}e_m$ and then replace $\Lambda_i$ with its maximum. The gap vanishes precisely when each positive term $e_i\Lambda_i$ has survival one.
3. If some selected $i<B$ has $e_i\Lambda_i>0$, take the earliest such slot. Earlier selected slots have $\Lambda_m\ge\Lambda_i>0$, so their hazards must vanish. Hence $s_i(S)=1$ and $L(S)>0$. The converse follows by summation. At each step the indicator of any lost old token is bounded by the number of lost old tokens. Take expectations and sum over steps.
4. A selected $i<B$ enters the visible prefix with probability $s_i(S)c_i$. Conditional on visibility its token has law $p_i^C$, so its expected contribution is $s_i(S)h_i^\psi$. The mutually exclusive events $B'=i$ remove old scores $W_i^\psi$ with probabilities $s_i(S)e_i$. Subtracting proves the drift and collecting coefficients gives the per-slot payoff. $\square$

Only scores recorded before this step enter $W_i^\psi$. A zero immediate loss leaves short-answer compliance and future stopping unresolved. For example, a saturated suffix after a one-token answer costs zero to hide, but the decoder can still produce unwanted text at subsequent masks if their laws change.

**Telemetry.** Split $L=L_{\mathrm{old}}+L_{\mathrm{unselected}}+L_{\mathrm{simultaneous}}$ by partitioning the inner sum for $\Lambda_i$ into old tokens, unselected masks and selected masks to the right. In particular,

$$
L_{\mathrm{simultaneous}}=\sum_{i\in S:\,i<B}s_i(S)e_i\sum_{j\in S:\,i<j<B} c_j .
$$

[The legacy event logger](../../src/rac_sampler.py#L1097) excludes simultaneous writes from its masked count. [The M3 selector](../../src/rac_sampler.py#L591) includes them in the risk numerator. Log all three expectations and their realized counterparts separately. For unselected masks, the realized exposure still uses the pre-write prediction. Also count occluded non-stop tokens with and without formatting-only tokens. Always keep those filters outside the token sampler.

### 4.2 Changes in predictions at surviving masks

**Proposition 3.1.** On a full canvas let $D_T=B_T$ and define the realized change in predictions at the remaining visible masks by

$$
R^{\mathrm{change}}_t=\sum_{j\in\mathcal M_t\setminus S:\ j<B_{t+1}}(c_{t+1,j}-c_{t,j}).
$$

The empty sum is zero, including the final write. For a scheduled empty step, log mask probabilities if this diagnostic is enabled. Then

$$
\mathbb E[D_{t+1}-D_t\mid H_t,S]=-L(S)+\mathbb E[R^{\mathrm{change}}_t\mid H_t,S].
$$

**Proof.** Temporarily keep the old prediction for each unselected mask that survives. An old token contributes $s_j(S)$ in expectation. A selected mask contributes $s_j(S)c_{t,j}$ by surviving and writing content. An unselected mask contributes the same expectation with its old predicted mass. Summing gives $D_t-L(S)$. Refreshing the remaining predictions adds exactly $R^{\mathrm{change}}_t$. $\square$

For example, two masks currently predict A and EOS with certainty. With one write, both choices have $J=L=0$. Suppose writing EOS first changes the next prediction at slot 0 to EOS, whereas writing A first leaves slot 1 saturated. The final prefixes are empty and A. The changes in remaining predictions are −1 and 0 respectively. This behavior is possible with inconsistent conditional laws.

Compute this diagnostic from the next scheduled forward. It contains effects of conditioning and the time schedule. It is **unavailable when choosing the current action**. Evaluate matched continuations to study neighbor effects. Restrict comparisons to a common mask domain when the active block changes.

### 4.3 Exact connection to M3 RAC

[The frozen configuration](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md#L9) uses $k=2$, the full pair space and a Plackett–Luce law. Set $v_i=\exp(m_i/0.15)$, $Z_v=\sum_i v_i$. For $i<j$ the unordered pair probability sums both sampling orders,

$$
Q_{\mathrm{PL15}}(\{i,j\})=\frac{v_i v_j}{Z_v}
\left(\frac{1}{Z_v-v_i}+\frac{1}{Z_v-v_j}\right).
$$

[The content statistic](../../src/rac_sampler.py#L74) equals $h_i^{\mathrm{Gini}}$. [The pair computation](../../src/rac_sampler.py#L591) uses $U_{\mathrm{joint}}=G_{\mathrm{Gini}}/2$ and, for $i<j<B$, the exact numerator $L(\{i,j\})=e_i\Lambda_i+c_i e_j\Lambda_j$. Define the effective risk price

$$
\lambda_t^{\mathrm{M3}}=
\begin{cases}
18/(D_t+10^{-6}) & D_t>10^{-8},\\
0 & \text{otherwise}.
\end{cases}
$$

The following laws share the PL prior, support, risk normalization and ordinary KL regularization.

$$
\begin{aligned}
Q_{\mathrm{M3}}(S)&\propto Q_{\mathrm{PL15}}(S)
 \exp\!\left[\tfrac32 G_{\mathrm{Gini}}(S)-\lambda_t^{\mathrm{M3}} L(S)\right],\\
Q_{\mathrm{pair}}^{\psi}(S)&\propto Q_{\mathrm{PL15}}(S)
 \exp\!\left[\tfrac32 J_\psi(S)-\lambda_t^{\mathrm{M3}} L(S)\right].
\end{aligned}
$$

The Gini pair intervention adds only the subtraction of $\tfrac32 E_{\mathrm{Gini}}$. When there are no visible old tokens it agrees with M3. Use exact enumeration in $O(M^2)$ for these pair controls. The original gain without eviction does not generally telescope to a retained potential.

Changing to a fixed price of 2 weakens the penalty at $D_t=2$ (about 9 to 2) and strengthens it at $D_t=36$ (about 0.5 to 2). Log the feasible spread of $L$ to identify states where this change can affect ordering. A state-dependent price known before action selection also works in the one-step DP. Keep the price inside the trajectory expectation when it varies.

## 5. SW-VCD selection algorithm

### 5.1 Canonical suffix and reference law

If $b$ of the selected positions come from a terminal suffix $U$, there are $\binom{|U|}{b}$ choices that can have the same immediate gain and loss. We restrict these choices to control their multiplicity. The restriction can change later predictions.

**Canonical representatives.** Fix $k = k_t$ and a total tie order over slots $\mathcal{M}_t$ matching the comparator $S_{\mathrm{det}} = \arg\min_{S \in \mathcal{S}_t} F(S)$, where $F(S) \triangleq \sum_{i \in S} \rho_i$ and $F_0 \triangleq F(S_{\mathrm{det}})$. Define the terminal filler set

$$
U \triangleq \big\{ i \in \mathcal{M}_t : i \ge B \ \text{or}\ (i < B,\ c_i = 0,\ \Lambda_i = 0) \big\}.
$$

Observe that $U$ forms a contiguous suffix of $\mathcal{M}_t$ (if $i < B$ satisfies $\Lambda_i = 0$, every later $j \in (i, B)$ satisfies $\tilde{c}_j = 0 \implies c_j = 0$ and $\Lambda_j = 0$). Let $I = (i_1 < i_2 < \dots < i_n) = \mathcal{M}_t \setminus U$ be the ordered **active prefix list** ($n = |\mathcal{M}_t \setminus U|$). For each filler count $b \in \{0, \dots, |U|\}$, allow **only the single canonical representative $U_b$** consisting of the $b$ smallest-$\rho_i$ members of $U$ (under $S_{\mathrm{det}}$'s exact tie order). Admissible canonical subsets are

$$
\Omega_t \triangleq \big\{ A \cup U_{k - |A|} : A \subseteq I,\ k - |U| \le |A| \le \min(k, n) \big\}, \qquad |\Omega_t| = \sum_{a = \max(0, k - |U|)}^{\min(k, n)} \binom{n}{a},
$$

which contains $S_{\mathrm{det}}$. All such suffix choices contribute zero to $(J_\psi,L)$ for fixed active positions. $U_b$ minimizes modal cost among them. Their writes can change future bidirectional logits, even behind the boundary. A certain stop with positive mass to its right remains active.

**Near-stop weighting.** On the active list use

$$
E \triangleq \max\!\left(1,\, \sum_{i \in I} e_i\right), \qquad w_i(\beta) \triangleq m_i^{\beta}\!\left(c_i + \frac{e_i}{E}\right)\ \ (i \in I), \qquad R_\beta(A \cup U_{k-|A|}) \triangleq \frac{1}{Z_\beta}\, e^{-\beta F(U_{k-|A|})} \prod_{i \in A} w_i(\beta),
$$

where $Z_\beta$ normalizes $R_\beta$ over $\Omega_t$.

**Lemma 5.1.** For $N\subseteq I$, $\sum_{i\in N}w_i\le 1+\sum_{i\in N}c_i$. Consequently the sum of products $\sum_{A\subseteq N:\,|A|=r}\prod_{i\in A}w_i$ is bounded by $(1+\sum_{i\in N}c_i)^r/r!$. Indeed $m_i^\beta\le1$, the total $e_i/E$ is at most one, and expansion of the $r$-th power counts each distinct product at least $r!$ times. This bound applies to factors from $N$ alone. It gives no lower bound on the probability of selecting a content slot.

### 5.2 Variational rule

Scan the active prefix $I = (i_1, \dots, i_n)$ left-to-right before drawing any candidate tokens. Any canonical action law $Q \in \Delta(\Omega_t)$ induces conditional inclusion probabilities $q_j(a \mid a_{<j}) = Q(a_j = a \mid a_1, \dots, a_{j-1})$ ($a \in \{0, 1\}$, $b_j = k - \sum_{\ell < j} a_\ell$ remaining slots to choose), while $R_\beta$ induces Markov transition conditionals $r_{j, b_j}(a) = R_\beta(a_j = a \mid b_j)$. Define the **survival-weighted conditional KL divergence**

$$
\mathcal{D}_{\mathrm{vis}}(Q \parallel R_\beta) \triangleq \mathbb{E}_Q\!\left[\sum_{j=1}^n \sigma_j(a_{<j})\, D_{\mathrm{KL}}\!\big(q_j(\cdot \mid a_{<j}) \,\Vert\, r_{j, b_j}(\cdot)\big)\right], \qquad \sigma_j(a_{<j}) \triangleq \prod_{\ell < j : a_\ell = 1} c_{i_\ell}.
$$

The penalty discounts downstream deviations by their prefix survival. When all active hazards vanish it equals the ordinary subset KL by the chain rule. At zero survival, distinct suffix laws can have zero penalty relative to each other.

Given a fixed score $\psi$, modal inverse temperature $\beta>0$, reward coefficient $\alpha\ge0$ and occlusion price $\lambda\ge0$, sample the set of writes from a maximizer

$$
Q^\circ_\psi\in\arg\max_{Q\in\Delta(\Omega_t)}
\left\{\alpha\,\mathbb E_Q[J_\psi(S)]-\lambda\,\mathbb E_Q[L(S)]
-\mathcal D_{\mathrm{vis}}(Q\parallel R_\beta)\right\}.
$$

We write $Q^\circ$ for the specific Bellman policy below. Its optimization runs over positions within this step. There is no prediction of future model logits in the objective. The fixed-price research candidates use $(\beta,\alpha,\lambda)=(4,0.5,2)$ for a controlled first comparison. Equal coefficients do not imply equal reward scales. Section 7 also tests sensitivity to scale. No optimal price is implied by Proposition 4.1.

| Selection law | Definition |
|---|---|
| Deterministic Strict TPP | Explicit fixed tie order and minimum $F$ on all eligible subsets. |
| Reference | $\alpha=\lambda=0$ with the Bellman continuation convention gives $R_\beta$. |
| Risk only | $\alpha=0$, $\lambda>0$. |
| Score only | $\alpha>0$, $\lambda=0$. Eviction remains part of the drift. |
| Full | Positive prices with the Gini or Shannon score. |
| Pair PL15 and M3 | Separate laws on all pairs, defined in §4.3. |

**Ties.** As $\beta\to\infty$ with $\alpha=\lambda=0$, the reference concentrates on modal minimizers in $\Omega_t$. Among ties the relative weights remain proportional to $\prod_{i\in A}(c_i+e_i/E)$. Two identical active content slots with $k=1$ keep probabilities $(1/2,1/2)$ for all $\beta$. A unique minimizer suffices for the deterministic limit.

### 5.3 Optional Hard-Certificate Mode (`Certified SW-VCD`)

When a hard distribution-free certificate relative to deterministic baseline $S_{\mathrm{det}}$ is explicitly required, `Certified SW-VCD` forms the mixture $Q_x = (1 - x)\delta_{S_{\mathrm{det}}} + x\, Q^\circ$ with $L_0 = L(S_{\mathrm{det}})$, $F^\circ = \mathbb{E}_{Q^\circ}[F]$, $L^\circ = \mathbb{E}_{Q^\circ}[L]$, $p_0 = Q^\circ(S_{\mathrm{det}})$, and $C(d, u) = u/d$ if $d > 0$ else $+\infty$:

$$
x_* \triangleq \min\!\big\{1,\, C(F^\circ - F_0, \Delta_F),\, C(L^\circ - L_0, \Delta_L),\, C(1 - p_0, \epsilon_t)\big\}, \qquad Q_t^{\mathrm{cert}} \triangleq Q_{x_*},
$$

with $\Delta_F,\Delta_L\ge0$ and $0\le\epsilon_t\le1$. An infinite allowance disables that constraint.

For example, let $L_0=12$, $L^\circ=0.05$, $F^\circ-F_0=1.5$, $\Delta_F=0.3$ and let the other constraints be slack. The modal budget sets $x_*=0.2$, yielding expected loss 9.61. The mixture gives up 80% of the possible repair in this example. A TV budget instead limits $x$ to $\epsilon_t/(1-p_0)$ when $p_0<1$. We evaluate the unprojected policy first and report any certification separately.

### 5.4 Bellman algorithm

Work in absolute slot order, or local coordinates with the clipping rule of Proposition 5. Use log-sum-exp over feasible actions only. The score vector is computed from the actual post-nucleus distribution. A stored conditional entropy in bits must be multiplied by $c_i\ln 2$ for Shannon. For Gini use the conditional probabilities on non-stop tokens. The current sampled token never enters the position score.

~~~text
SW_VCD_Step(H_t, k, ψ, β, α, λ, certified=False, ΔF=∞, ΔL=∞, ε=1):
    logits <- scheduled forward at H_t, with MASK excluded from the vocabulary
    if k = 0: keep the canvas and scores unchanged, advance t and return
    compute r_i, s_i, p_i and m_i, ρ_i for eligible masks
    compute e_i and c_i from p_i, using non-stop support to detect c_i = 0
    for each eligible i:
        if c_i = 0: h_i <- 0
        else: h_i <- sum_{v outside D with p_i(v)>0} p_i(v) ψ(p_i(v)/c_i)
    B <- current boundary in the working coordinates
    compute Λ_i and W_i from the visible suffix, including old in-block writes
    if k = M:
        S <- M_t
        x* <- 1                                    // singleton law, TV = 0
        goto Write
    S0 <- first k slots by (ρ_i, tie key)
    F0 <- F(S0)
    form I and U from §5.1 and precompute U_b costs for 0 <= b <= min(k, |U|)
    n <- |I|
    g_i <- α(h_i - e_i W_i) - λ e_i Λ_i for i in I
    E <- max(1.0, sum_{i in I} e_i)
    log_w[j] <- β * log(m_{I[j]}) + log(c_{I[j]} + e_{I[j]} / E)   for j = 1..n  (exact log-space)

    // Backward Bellman DP in O(kM)
    for b = 0..k:
        if b <= |U|:
            logZ[n+1, b]  <- -β * F(U_b)
            V[n+1, b]     <- 0.0
            Rloss[n+1, b] <- 0.0
            Cost[n+1, b]  <- F(U_b)      // unscaled modal surprisal F
        else:
            logZ[n+1, b]  <- -inf
    for j = n down to 1:
        i <- I[j]
        for b = 0..k with b <= n - j + 1 + |U|:
            initialize π[j,b,0] and π[j,b,1] to zero
            for a in {0, 1} with 0 <= b - a <= n - j + |U|:
                child <- (j + 1, b - a)
                l[a] <- (a * log_w[j]) + logZ[child]
                d[a] <- 1.0 if a = 0 else c_i
                f[a] <- (a * g_i) + d[a] * V[child]
            logZ[j, b]  <- logsumexp_{feasible a}(l[a])
            V[j, b]     <- logsumexp_{feasible a}(l[a] + f[a]) - logZ[j, b]
            π[j, b, feasible a] <- softmax_{feasible a}(l[a] + f[a])
            Rloss[j, b] <- sum_{feasible a} π[j, b, a] * (a * e_i * Λ_i + d[a] * Rloss[j+1, b-a])
            Cost[j, b]  <- sum_{feasible a} π[j, b, a] * (a * ρ_i       + Cost[j+1, b-a])

    // Projection on the segment in §5.3
    if certified:
        F° <- Cost[1,k]; L° <- Rloss[1,k]; L0 <- L(S0)
        log_p0 <- sum of log branch probabilities along S0, updating b at each slot
        one_minus_p0 <- -expm1(min(0, log_p0))
        x* <- min(1, C(F° - F0, ΔF), C(L° - L0, ΔL), C(one_minus_p0, ε))
    else:
        x* <- 1

    if Uniform[0,1) from the position stream >= x*:
        S <- S0
    else:
        S <- ∅; b <- k
        for j = 1..n:
            a <- Bernoulli(π[j,b,1]) from the position stream
            if a = 1: insert I[j] into S; b <- b - 1
        S <- S ∪ U_b
    assert |S| = k and S is a subset of eligible masks

Write:
    draw Y_i independently from p_i for i in S with separate token randomness
    B_new <- min({B} ∪ {i in S with Y_i in D})
    for i in S with i < B_new:
        store d_i <- ψ(p_i(Y_i)/c_i)
    write S simultaneously, retaining earlier blocks and visible scores before B_new
    update global boundary from absolute stop positions and update gap sums
    advance to the next scheduled step
~~~

For a singleton action, calculate any requested telemetry directly. When $n=0$ the terminal row handles the entire action. Use log-softmax for the baseline path probability to avoid underflow. Compute the optional redistribution diagnostic after the next forward using §4.2, separately from the selector.

## 6. Guarantees and scope

### Theorem 4 (Exact Survival-Weighted Variational Optimality, Measurability, Projection, and $O(kM)$ Complexity)

For finite logits on retained support, finite prices $\beta > 0$ and $\alpha, \lambda \ge 0$, and the canonical family $\Omega_t$:

1. **Variational Optimality & Survival Uniqueness.** The backward DP value $V_{1, k}$ equals $\max_{Q \in \Delta(\Omega_t)} \{\alpha \mathbb{E}_Q[J(S)] - \lambda \mathbb{E}_Q[L(S)] - \mathcal{D}_{\mathrm{vis}}(Q \parallel R_\beta)\}$, attained by the Markov policy $Q^\circ$ defined by branch kernels $\pi_{j, b}$. For any competitor $Q \in \Delta(\Omega_t)$, the exact suboptimality gap is

$$
\mathrm{Gap}(Q) = \mathbb{E}_Q\!\left[\sum_{j=1}^n \sigma_j(a_{<j})\, D_{\mathrm{KL}}\!\big(q_j(\cdot \mid a_{<j}) \,\Vert\, \pi_{j, b_j}(\cdot)\big)\right] \ge 0.
$$

Hence $\pi_{j,b}$ is unique at every reachable decision history with positive survival ($\sigma_j > 0$). At histories where $\sigma_j = 0$, zero survival annihilates subsequent terms and the Markov policy fixes the remaining suffix as if reached alive.
2. **Strict $\mathcal{F}_t$-Measurability.** Every input $(\rho_i, e_i, c_i, h_i, \Lambda_i, W_i, g_i)$ is $\mathcal{F}_t$-measurable, so with fresh position randomness, $S_t \perp Y_t \mid \mathcal{F}_t$ (identity-blindness holds).
3. **Certified Segment Projection.** On the segment $Q_x = (1-x)\delta_{S_{\mathrm{det}}} + x Q^\circ$ ($x \in [0, 1]$), $Q_{x_*}$ uniquely minimizes $D_{\mathrm{KL}}(Q_x \parallel Q^\circ)$ subject to $\mathbb{E}_{Q_x}[F] \le F_0 + \Delta_F$, $\mathbb{E}_{Q_x}[L] \le L_0 + \Delta_L$, and $\mathrm{TV}(Q_x, \delta_{S_{\mathrm{det}}}) \le \epsilon_t$.
4. **Complexity.** After token statistics are computed, a step with $k_t\ge1$ takes $O(k_t M_t)$ arithmetic and DP storage with the gap representation below. Across a trajectory, selector time is $O(L+T+\sum_t k_t M_t)$ and peak storage is $O(L+\max_t k_tM_t)$. These bounds exclude model execution, vocabulary operations, optional telemetry and exhaustive pair controls. Empty steps skip the selector.

**Proof.**
*(1)* By construction of `logZ`, $Z_{j,b} = Z_{j+1,b} + w_{I[j]}(\beta) Z_{j+1,b-1}$ (dropping infeasible branches), with terminal $Z_{n+1, b} = e^{-\beta F(U_b)}$ for $b \le |U|$. Hence the reference conditional satisfies $r_{j,b}(a) = \exp(l_a) / Z_{j,b}$. On any surviving prefix reaching state $(j, b)$ with survival factor $\sigma_j$, selecting $a \in \{0, 1\}$ collects immediate reward $a\, g_{I[j]}(\alpha, \lambda)$ (`Theorem 3(4)`) and scales all downstream rewards and conditional KL penalties by survival factor $d_a = c_{I[j]}^a$ (take $d_0=1$ even at $c_{I[j]}=0$). For any probability vector $u$ supported on feasible branches at $(j, b)$ and branch payoffs $f_a = a g_{I[j]} + d_a V_{j+1, b-a}$, algebraic expansion gives the **Bellman Donsker–Varadhan identity**:

$$
\sum_a u_a f_a - D_{\mathrm{KL}}(u \Vert r_{j,b}) = \log\!\sum_a r_{j,b}(a) e^{f_a} - D_{\mathrm{KL}}\!\left(u \,\Big\Vert\, \pi_{j,b}\right), \qquad \pi_{j,b}(a) \triangleq \frac{r_{j,b}(a) e^{f_a}}{\sum_{a'} r_{j,b}(a') e^{f_{a'}}}.
$$

Note $\log \sum_a r_{j,b}(a) e^{f_a} = \log \sum_a e^{l_a + f_a} - \log Z_{j,b} = V_{j,b}$. Multiplying by $\sigma_j(a_{<j})$, taking expectations under any $Q \in \Delta(\Omega_t)$, and telescoping from $j=1\dots n$ with $V_{n+1, \cdot} \equiv 0$ gives

$$
\alpha \mathbb{E}_Q[J(S)] - \lambda \mathbb{E}_Q[L(S)] - \mathcal{D}_{\mathrm{vis}}(Q \parallel R_\beta) = V_{1, k} - \mathbb{E}_Q\!\left[\sum_{j=1}^n \sigma_j(a_{<j}) D_{\mathrm{KL}}(q_j \Vert \pi_{j, b_j})\right].
$$

Nonnegativity of KL establishes optimality of $Q^\circ$ ($q_j \equiv \pi_{j,b_j}$) and uniqueness whenever $\mathbb{E}_Q[\sigma_j \mathbf{1}\{\text{history at }(j, b_j)\}] > 0$. Backward induction on $(j, b)$ likewise confirms `Rloss[1,k]` equals $L^\circ = \mathbb{E}_{Q^\circ}[L(S)]$ (weighted by $d_a$ since loss multiplies by survival) and `Cost[1,k]` equals $F^\circ = \mathbb{E}_{Q^\circ}[F(S)]$ (survival factor $1$, since modal cost applies to every chosen slot including fillers).

*(2)* All inputs are functions of pre-draw history. Earlier scores are fixed when computing the new action. Independent position and token randomness therefore gives conditional independence.

*(3)* Because $\mathbb{E}_{Q_x}[F] - F_0 = x(F^\circ - F_0)$, $\mathbb{E}_{Q_x}[L] - L_0 = x(L^\circ - L_0)$, and $\mathrm{TV}(Q_x, \delta_{S_{\mathrm{det}}}) = 1 - [(1-x) + x p_0] = x(1 - p_0)$, feasibility holds on $[0, x_*]$. Since $x \mapsto D_{\mathrm{KL}}(Q_x \parallel Q^\circ)$ is strictly convex (when $Q^\circ \ne \delta_{S_{\mathrm{det}}}$) with unique global minimum $0$ at $x = 1$, it is strictly decreasing on $[0, 1]$ and uniquely minimized on $[0, x_*]$ at $x = x_*$.

If $Q^\circ=\delta_{S_{\mathrm{det}}}$, the entire segment represents the same law.

*(4)* There are at most $(n+1)(k+1)$ cells, two branches per cell and one forward scan. Repeated minimum selection yields the necessary top $k$ slots and filler prefix costs in $O(kM)$. Maintain the masks in a linked list with the count and score sum of committed tokens between adjacent masks, including the terminal gap before the boundary. A reverse scan computes the two suffix sums in $O(M)$. Each write merges gaps or cuts the visible list at a newly written stop. Keep hidden masks eligible and disregard hidden gap contents. Initialization costs $O(L)$, and each write requires constant work after indexing. For a full canvas with even $L$ and $k_t=2$, the sum of $k_tM_t$ is $L^2/2+L$. A dense rescan of all $L$ positions each step instead adds $O(TL)$. $\square$

---

### Proposition 4.1 (Easy-First Dominance and Anti-Inversion Criterion)

For active slots with $e_i=0$ throughout $I$, use $u_i=-\beta\rho_i+\alpha h_i^\psi$. Compare exchanges between active slots with the same filler count.

1. Define the **critical slope** $\kappa(H_t) \triangleq \min\big\{\frac{\rho_j - \rho_i}{h_j - h_i} : \rho_i < \rho_j,\ h_i < h_j\big\}$ ($\min \varnothing \triangleq +\infty$). Strict Easy-First preference ($u_i > u_j$ for all $\rho_i < \rho_j$) holds iff $\alpha / \beta < \kappa(H_t)$. Weak ordering holds iff $\alpha/\beta \le \kappa(H_t)$. At least one inversion occurs iff $\alpha/\beta > \kappa(H_t)$. For fixed filler count, the subset probability is proportional to the exponential of the sum of active scores.
2. For Shannon only, when ranking and actual post-nucleus sampling laws coincide ($r_i = p_i$ with $e_i = 0$), unit pricing $(\beta=1, \alpha=1)$ yields

$$
u_i = H(p_i) - H_\infty(p_i) = \sum_{v \in \operatorname{supp}(p_i)} p_i(v) \log \frac{m_i}{p_i(v)} \ge 0,
$$

with equality iff $p_i$ is uniform on its support. This ranks a nonuniform law above a uniform law at unit prices. Two nonuniform laws require direct comparison.

**Proof.** For $\rho_i < \rho_j$, $u_i - u_j = \beta(\rho_j - \rho_i) - \alpha(h_j - h_i)$. If $h_i \ge h_j$, $u_i > u_j$ unconditionally since $\beta > 0, \alpha \ge 0$. If $h_i < h_j$, $u_i > u_j \iff \alpha/\beta < (\rho_j - \rho_i)/(h_j - h_i)$, whose minimum over all such pairs defines $\kappa(H_t)$. For Shannon under $r_i = p_i, c_i = 1$, $-\rho_i + h_i = \log m_i - \sum_v p_i(v)\log p_i(v) = \sum_v p_i(v)\log(m_i/p_i(v)) \ge 0$ because $m_i = \max_u p_i(u) \ge p_i(v)$ everywhere on support, vanishing iff $p_i(v) = m_i$ on support. $\square$

*Numerical Verification of Unit-Price Inversion & Qualifications:*

| Slot Profile (Content)                     | $\rho_i$ |  $h_i$  |       Unit Price $(\beta,\alpha)=(1,1)$       | Scaled $(\beta,\alpha)=(4, 0.5)$ |
| :----------------------------------------- | :--------: | :-------: | :---------------------------------------------: | :--------------------------------: |
| `Confident Easy-First` `(0.92, 0.08)`  | `0.083` | `0.279` |      `+0.195` *(rank #2 — inverted)*      | **`-0.194`** *(rank #1)* |
| `Clean Bimodal` `(0.50, 0.50)`         | `0.693` | `0.693` |             `0.000` *(rank #3)*             | **`-2.426`** *(rank #2)* |
| `Noisy Heavy Tail` `(0.25 + 15×0.05)` | `1.386` | `2.593` | **`+1.207`** *(rank #1)* | **`-4.248`** *(rank #3)* |

Here $\kappa = 0.36477$, so $\alpha/\beta = 0.125 < \kappa$ cleanly restores Easy-First ordering (`(1, 1)` violates $\alpha/\beta = 1 > \kappa$). $\beta > \alpha$ alone does not prevent inversion universally (arbitrarily small $\rho_j - \rho_i$ with large $h_j - h_i$ can make $\kappa$ arbitrarily small). Equal temperatures ($T_{\mathrm{rank}} = T_{\mathrm{sample}}$) need not imply $r_i = p_i$ after top-$p$ truncation.

---

### Proposition 4.2 (Exact Monotonicity of Expected Immediate Occlusion in $\lambda$)

Fix history $H_t$ and prices $(\beta > 0, \alpha \ge 0)$. Let $Q_{\lambda}$ denote an optimizer of Theorem 4 at occlusion weight $\lambda \ge 0$, with expected immediate loss $L^\circ_{\lambda} \triangleq \mathbb{E}_{Q_\lambda}[L(S)]$. For any $0 \le \lambda_1 < \lambda_2$,

$$
(\lambda_2 - \lambda_1)\big(L^\circ_{\lambda_2} - L^\circ_{\lambda_1}\big) \le 0 \implies L^\circ_{\lambda_2} \le L^\circ_{\lambda_1}.
$$

Increasing $\lambda$ can never increase optimal expected one-step occlusion at a fixed state.
This monotonicity holds at fixed history, score, feasible set and reference. It gives no monotonicity claim for trajectory accuracy or final length.

**Proof.** Write $\Phi_\lambda(Q) \triangleq \alpha \mathbb{E}_Q[J(S)] - \mathcal{D}_{\mathrm{vis}}(Q \parallel R_\beta) - \lambda \mathbb{E}_Q[L(S)]$. Optimality of $Q_{\lambda_1}$ and $Q_{\lambda_2}$ gives $\Phi_{\lambda_1}(Q_{\lambda_1}) \ge \Phi_{\lambda_1}(Q_{\lambda_2})$ and $\Phi_{\lambda_2}(Q_{\lambda_2}) \ge \Phi_{\lambda_2}(Q_{\lambda_1})$. Adding both inequalities cancels $\alpha \mathbb{E}[J] - \mathcal{D}_{\mathrm{vis}}$ and leaves $(\lambda_2 - \lambda_1)(L^\circ_{\lambda_1} - L^\circ_{\lambda_2}) \ge 0$. $\square$

---

### Corollary 4.1 (Pathwise Fidelity, Cut-Gap Bound, TV-Repair Trade-Off, and Conditional Accuracy)

Let $\mathbb{P}_0$ denote the deterministic-order (`Strict TPP Det`, $S_{\mathrm{det}}$) baseline sharing identical token laws $p_i$ and schedule $k_t$, and let $\delta_t(H_t) \triangleq 1 - Q_t(S_{\mathrm{det}})$ (so $\delta_t = 1 - p_0$ for primary $Q^\circ$ and $\delta_t = x_*(1 - p_0) \le \epsilon_t$ for certified $Q_{x_*}$).

1. **One-Step & Pathwise TV Identity.** The one-step next-canvas total variation is $\mathrm{TV}(K_t^Q(\cdot \mid H_t), K_t^{\mathbb{P}_0}(\cdot \mid H_t)) = \delta_t(H_t)$. The path identity below holds for complete action-token trajectories. Its inequalities assume deterministic budgets $\delta_t(H_t)\le\epsilon_t$ at every baseline-reachable history. This probability of changing the whole subset differs from Stage I displacement.

$$
\mathrm{TV}(\mathbb{Q}, \mathbb{P}_0) = 1 - \mathbb{E}_{\mathbb{P}_0}\!\left[\prod_{t=0}^{T-1} (1 - \delta_t(H_t))\right] \le 1 - \prod_{t=0}^{T-1}(1 - \epsilon_t) \le \sum_{t=0}^{T-1} \epsilon_t.
$$

2. **Cut-Gap Concentration Bound for `Certified SW-VCD`.** For $0 < k_t < M$, let $\gamma_t \triangleq \rho_{(k_t+1)} - \rho_{(k_t)} \ge 0$ be the $k_t$-th modal min-entropy gap. Whenever $\gamma_t > 0$,

$$
\gamma_t\, \mathbb{E}_{Q_t}|S \setminus S_{\mathrm{det}}| \le \mathbb{E}_{Q_t}[F] - F_0 \le \Delta_F \implies \delta_t(H_t) \le \min\!\left(1,\, \epsilon_t,\, \frac{\Delta_F}{\gamma_t}\right).
$$

For a pre-draw content set $C\subseteq\mathcal M_t$, let $\gamma_t^C$ be the minimum cost increase of a single exchange touching $C$ from $S_{\mathrm{det}}$. For a positive gap, $\Pr(S\cap C\ne S_{\mathrm{det}}\cap C)\le\min(\epsilon_t,\Delta_F/\gamma_t^C)$. For a zero gap use only the TV budget. With no such exchange the event is impossible.

3. **Baseline-TV vs. Occlusion-Repair Trade-Off.** For any law $Q\in\Delta(\Omega_t)$ and $0\le\epsilon\le1$ at a state with $L_0 = L(S_{\mathrm{det}})$ and $L_{\min} = \min_{S \in \Omega_t} L(S)$,

$$
\mathrm{TV}(Q, \delta_{S_{\mathrm{det}}}) \le \epsilon \implies \mathbb{E}_Q[L] \ge L_0 - \epsilon(L_0 - L_{\min}),
$$

and this lower bound is sharp (attained by shifting mass $\epsilon$ from $S_{\mathrm{det}}$ to a minimizer of $L$).

4. **Bounded Metric & Conditional Value-Increment Accuracy Certificate.** For any bounded outcome metric $f(\Phi(z_T)) \in [0, 1]$ (including per-draw factual accuracy), $|\mathbb{E}_{\mathbb{Q}}[f] - \mathbb{E}_{\mathbb{P}_0}[f]| \le \mathrm{TV}(\mathbb{Q}, \mathbb{P}_0)$ (for a distribution-free $-0.03$ 32-step certificate, uniform $\epsilon_t \le 1 - 0.97^{1/32} \approx 0.000951$ suffices). Sharper conditional guarantees hold via baseline value-to-go $V_t^0(H)$ and advantage $A_t^0(H, S) \triangleq \mathbb{E}[V_{t+1}^0(H') \mid H, S] - V_t^0(H)$: $\mathrm{Acc}_Q - \mathrm{Acc}_0 = \sum_t \mathbb{E}_{\mathbb{Q}}[A_t^0(H_t, S_t)]$. Suppose the certified budgets hold wherever $\mathbb Q$ visits, and for deterministic $a_t,b_t\ge0$ every such state and supported action satisfies $A_t^0(H, S) \ge -a_t(F(S)-F_0) - b_t \mathbf{1}\{S \ne S_{\mathrm{det}}\}$. Then $\mathrm{Acc}_Q - \mathrm{Acc}_0 \ge -\sum_t (a_t \Delta_F + b_t \epsilon_t)$. A finite set of continuation forks alone cannot certify a uniform advantage bound.

**Proof.** Distinct subsets $S \ne S'$ unmask distinct `MASK` coordinates, giving disjoint successor canvas supports and identical conditional token laws when $S=S'$, so next-canvas TV equals subset TV $= \delta_t$. On any baseline-compatible trajectory $(S_{\mathrm{det}}(H_0), Y_0, \dots)$, the trajectory likelihood ratio is $\prod_t Q_t(S_{\mathrm{det}}(H_t) \mid H_t) = \prod_t (1 - \delta_t(H_t)) \le 1$, while non-baseline paths carry zero $\mathbb{P}_0$-mass. Integrating $\min(\mathbb{Q}, \mathbb{P}_0)$ gives (1). For (2), swapping $r \ge 1$ slots out of $S_{\mathrm{det}}$ increases $F$ by at least $r \gamma_t$, so Markov's inequality on $\mathbf{1}\{S \ne S_{\mathrm{det}}\} \le |S \setminus S_{\mathrm{det}}|$ yields (2) (and restricting swaps to touch $C$ gives the $C$-specific bound). For (3), $L_0 - \mathbb{E}_Q[L] = \sum_{S \ne S_{\mathrm{det}}} Q(S)(L_0 - L(S)) \le (L_0 - L_{\min}) \sum_{S \ne S_{\mathrm{det}}} Q(S) = (L_0 - L_{\min})\mathrm{TV}(Q, \delta_{S_{\mathrm{det}}}) \le \epsilon(L_0 - L_{\min})$. Part (4) follows from the variational definition of TV and telescoping $\mathbb{E}_{\mathbb{Q}}[V_T^0 - V_0^0]$. $\square$

---

### Corollary 4.2. Prefix entropy and finite-sample reachability

For the displayed token prefix $X=\Phi(z_T)$, including its length, any identity-blind decoder under §1 satisfies

$$
H(X\mid q)\ \ge\ \mathbb E[P_T^{\mathrm{Shannon}}]
\ \ge\ \mathbb E[P_T^\psi]
\ =\ \sum_{t=0}^{T-1}\mathbb E[J_\psi(S_t)].
$$

All expectations here refer to **one fixed trajectory law**. Both scores may be logged on the same draws. This ordering does not compare the entropies of two decoders that use different policies.

For unprojected SW-VCD with a fixed $\alpha>0$, write $V_t=V_{1,k_t}(H_t)$, $\mathcal D_t=\mathcal D_{\mathrm{vis}}(Q^\circ_t\parallel R_{\beta,t})$ and $L_t^\circ=\mathbb E_{Q^\circ_t}L(S)$. Then

$$
\alpha H(X\mid q)\ge\sum_t\mathbb E[V_t+\mathcal D_t+\lambda_t L_t^\circ]\ge\sum_t\mathbb E[V_t].
$$

For the certified mixture, use $(1-x_*)\alpha J_\psi(S_{\mathrm{det}})+x_*[V_t+\mathcal D_t+\lambda_t L_t^\circ]$ for the first summand inside the expectation and evaluate histories under that mixture. When a singleton action is forced, define $V_t=\alpha J_\psi(S)-\lambda_t L(S)$ and $\mathcal D_t=0$.

**Proof.** Serialize each step into its action and $k_t$ token draws ordered by slot. Let $U_{t,0}$ denote the preceding path before the action and $U_{t,r}$ the path just before token $r$, including the current action. The slot index $i_{t,r}$ is determined by $U_{t,r}$. Write $Y_{t,r}^*=Y_{t,i_{t,r}}$. With the prompt implicit in every conditioning set, the chain rule gives

$$
H(X\mid q)=\sum_t\left[
 I(X;S_t\mid U_{t,0})+
 \sum_{r=1}^{k_t}\mathbb E\,
 D_{\mathrm{KL}}\!\left(\mathcal L(Y_{t,r}^*\mid X,U_{t,r})
 \,\Vert\,p_{t,i_{t,r}}\right)\right].
$$

Indeed $X$ is a deterministic function of the complete path, and the conditional law before each draw is $p_{t,i_{t,r}}$ by independence. The action terms are nonnegative. For $i=i_{t,r}<B_T$, the posterior is a point mass at $X_i$ and its KL is $-\log p_{t,i}(X_i)=-\log c_{t,i}-\log p_{t,i}^C(X_i)\ge d_i^{\mathrm{Shannon}}\ge d_i^\psi$. For hidden tokens use KL nonnegativity. Sum over each written position once, telescope Theorem 3 from $P_0^\psi=0$ and substitute Theorem 4. $\square$

**Answer groups.** Assume a fixed matcher assigns each draw to at most one valid group or to the invalid category. With $p_g,a,C_2$ as in §2.1 and $G_q>0$ gold groups, for $K\ge1$ conditionally independent and identically distributed draws,

$$
\mathbb{E}[\#\text{valid groups}] = \sum_{g=1}^{G_q} \big[1 - (1 - p_g)^K\big] \ge \max\!\left\{a,\ Ka - \binom{K}{2} C_2\right\}, \qquad \mathbb{E}[\mathrm{Recall@}K] = \frac{\mathbb{E}[\#\text{valid groups}]}{G_q}.
$$

**Proof.** For $N_g$ hits on group $g$, the probability of at least one hit is $1-(1-p_g)^K$. Sum the indicators and use $\mathbf1\{N_g>0\}\ge N_g-\binom{N_g}{2}$. Taking expectations gives the second lower bound. The group count also dominates the indicator that the first draw is valid. This gives $a$ after taking expectations. Under the deterministic budgets of Corollary 4.1, each baseline path retains at least $\prod_t(1-\epsilon_t)$ of its probability. Thus $p_g\ge p_g^0\prod_t(1-\epsilon_t)$ for the certified policy. $\square$

For InfChat let $V,V'$ indicate valid draws and $d$ their embedding dissimilarity. Conditional on a prompt, $\mathrm{SVP}=\mathbb E[VV'd]=\Pr(VV'=1)\mathbb E[d\mid VV'=1]$ when the conditioning event has positive probability. Compute SVP per prompt, with zero contribution when no pair qualifies. Report conditional dissimilarity as undefined there. Average prompt scores directly because multiplying two marginal averages can misrepresent the paired result.

The two proofs address different objects. Many token prefixes can map to a single answer or to invalid. For example, any number of equiprobable paraphrases of one valid answer can increase token entropy while the number of reachable groups remains one.

### Proposition 5. Block-local selection and independent draws

In [fixed-block decoding](../../src/block_order_sampler.py#L117) let $[o,o+b)$ be the current block. Earlier blocks are complete and future blocks have no writes. Set $B^{(b)}=\min(b,\max(0,B_t-o))$. Translate eligible masks to local indices $i'=i-o$ and construct all suffix statistics, $U,I,\Omega_t,R_\beta$ and the DP in this block. When $B_t\le o$ every eligible slot is hidden and $J=L=0$. Otherwise for $o\le i<o+B^{(b)}$ use

$$
W_{i'}^{(b),\psi}=\sum_{j\in\mathcal O_t:\ i<j<o+B^{(b)}}d_j^\psi,\qquad
\Lambda_{i'}^{(b)}=\sum_{i<j<o+B^{(b)}}\tilde c_j .
$$

**Claim and proof.** Theorems 3 and 4 solve this clipped problem exactly. A new stop cannot evict tokens in earlier blocks. It can evict old tokens written in an earlier iteration of the current block. For example, an old score $d>0$ at $o+2$ is lost if the next write at $o+1$ is a certain stop. If this is the only old token to the right before $B_t$, then $W^{(b),\psi}_1=d$ and $L_{\mathrm{old}}=1$. Keeping these within-block scores makes the retained drift equal to the global drift for the same action and token laws.

If future mask predictions were available, set $C_{\mathrm{future}}=\sum_{o+b\le j<B_t}c_{t,j}$. For an action inside the block,

$$
L_{\mathrm{global}}(S)-L_{\mathrm{block}}(S)
=C_{\mathrm{future}}\left(1-\prod_{i\in S:\ i<B_t}c_i\right).
$$

Each future position is lost exactly when a new stop precedes the boundary. A positive future mass may turn a terminal filler into an active slot, changing the reference and even its support. Global policy equivalence therefore does not follow. No future-block logits are requested. The local boundary used for clipping is a sentinel at the block end when no stop is present. Only an actual stop can change the global boundary.

With frozen settings, fixed schedule and no cross-draw dependence, each trajectory is the same deterministic function of $q$ and its own independent position and token random streams. This yields i.i.d. draws conditional on $q$. The selector uses zero additional model forwards. Record wall time and memory separately from forward counts. $\square$

## 7. Proposed Stage II-F evaluation

### 7.1 Controls at matched states

Keep model weights, nucleus rule, token temperature, ranking temperature, slot alignment, step budgets and prompt formatting fixed for each matched comparison. Start with the [M3 settings](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) of BF16, $T_{\mathrm{sample}}=T_{\mathrm{rank}}=0.6$, pre-nucleus ranking and top-p 0.95. Confirm actual sampler support on each architecture. Here $K=8$ counts draws and $k_t=2$ counts writes per scheduled step.

| Arm | Position law | Comparison |
|---|---|---|
| B0 | Explicit Strict TPP Det | Deterministic anchor |
| B1 | Pair PL15 | Stochastic ordering versus B0 |
| B2 | Frozen M3 RAC(3,18) | Incumbent versus B1 |
| A1 | $Q_{\mathrm{pair}}^{\mathrm{Gini}}$ in §4.3 | Eviction only versus B2 |
| A2 | $Q_{\mathrm{pair}}^{\mathrm{Shannon}}$ | Score change versus A1, same coefficient |
| A3 | A1 with fixed $\lambda=2$ | Risk normalization versus A1 |
| A4 | $R_4$ on canonical subsets | Reference alone |
| A5 | SW-VCD with $(4,0,2)$ | Risk only versus A4 |
| A6 | SW-VCD with $(4,0.5,0)$, separately for each score | Retained score only versus A4 |
| A7 | SW-VCD Shannon with $(4,0.5,2)$ | Full Shannon |
| A8 | SW-VCD Gini with $(4,0.5,2)$ | Full Gini versus A7 and the matching A6 |

All triples use $(\beta,\alpha,\lambda)$. Treat A1 as the first implementation check against B2. Consider both A7 and A8 for screening. Record the following additional replay contrasts before interpreting a change in downstream performance.

1. **Reference and support.** On all pairs compare PL15 to the uncorrected product law with weights $m_i^4$. Then restrict the product law to canonical representatives and finally apply the near-stop factor. Keep rewards off for this sequence. Report the mass removed, ties, filler counts and content inclusion.
2. **Regularizer.** Enumerate the ordinary-KL optimum $Q_{\mathrm{ordinary}}(S)\propto R_\beta(S)\exp(\alpha J_\psi(S)-\lambda L(S))$ on exactly the same $\Omega_t$ as A7 or A8. Compare to the Bellman policy with identical prices and score. Their equality when every active hazard vanishes is a useful check. Report both ordinary KL and survival-weighted KL.
3. **Scale.** Compare equal coefficients and a secondary calibration matching mean policy displacement from the same reference on development states. Record the calibration rule and freeze a single coefficient per variant before validation. Do not tune per model or per task. Use the Shannon unit-price example only as a hazard-free sanity check.
4. **Exposure.** Report $\min_S L(S)$, its feasible range, old, unselected and simultaneous terms, $D_t$, $G_\psi$, $E_\psi$, realized $P_T^\psi$, content displacement, the probability of selecting a slot whose ranking mode is non-stop, and runtime. Log both scores on identical draws. Separate certain stops, near stops, forced writes, zero survival and positions behind the boundary.

### 7.2 Matched continuations

- For hypothesis H1 in §2.3, hold the ranking support and ordering mechanism fixed while changing whether ranking reads the sampled token. Report both deterministic and PL20 settings. Estimate $a_i(v)$ and $\pi_i$ on identical states. Use independent resamples or exact acceptance probabilities with uncertainty and support counts. Report excluded zero-inclusion slots.
- For stopping, start at step 0 and include histories with a previously committed boundary. Retain identical canvas, schedule, marks and block context. Match actions on $k_t,F(S),L_{\mathrm{old}}(S)$, varying masked exposure. Also compare similar-loss actions with different neighboring stop locations. Log residual imbalance in score gain, hazard and position. Define matching tolerances on development data, then freeze them. Report overlap and empty strata separately.
- Run both actions with the same continuation rule. Align position and token randomness across arms by prompt, seed, draw, step and absolute slot, with independent streams across draws. For small subsets, use a common enumeration and inverse CDF for coupling checks. Report the action effect separately from any claim of mediation.
- Measure $R_t^{\mathrm{change}}$ and changes in pre- and post-nucleus hazards by distance to the new stop, including positions 0 and 1. Record restoration of content support, normalized empties including U+200B, spurious refusal, legitimate short answers, premature stops, formatting-only occlusion and lexical occlusion. Include a blinded quality check.
- For order, compare complete output-group frequencies including invalid outcomes with a paired prompt-level distributional test. Report stop and content displacement separately. A non-significant temperature interaction alone cannot establish order invariance.

### 7.3 Prospective rollout and decision rule

Use development data and archived validation states for screening. Before new rollouts, record a shortlist, global prices, seeds, blinded rubric, uncertainty procedure, stopping rule and multiplicity families. Reserve new seeds for the selected comparisons. Reusing validation prompts estimates seed variability on known prompts and does not supply independent prompt-level confirmation. Report all screened arms and exclusions.

Retain B0, B1 and B2 in the rollout. Compare with C00, schedule-matched EGI and TLC 1.0. Report DAEDAL with its actual per-task forward counts in a separate comparison. Evaluate Dream-v0-Instruct-7B and LLaDA-8B-Instruct separately, then test transfer without tuning on SDAR-8B-Chat-b32 and LLaDA2.0-mini with block length 32.

**Proposed adoption criteria for a new amendment.** Use paired prompt means after averaging seeds within prompt. Use paired prompt bootstrap intervals and Holm-adjusted paired permutation tests for the primary model contrasts. Report seeds individually. The following proposed thresholds apply to candidate screening and do not change II-E.

| Endpoint | Candidate requirement |
|---|---|
| InfChat, primary | Positive SVP and valid distinct-idea lift over B0. Require a positive SVP improvement over B2 with Holm-adjusted $p<0.05$ on the two primary models. Report B1 contrasts and both SVP components. Require Clean change at least −0.05 versus B0 and B2 and acceptable blinded non-refusal quality under the predeclared rubric. |
| CoverageQA, secondary | Positive macro Recall@8 change over B0, paired lower 95% accuracy interval at least −0.03 versus B0, and no decrease in mean accuracy on narrow or mid strata. Report uncertainty, per-prompt counts, valid groups, rarefaction and the §2.1 pair diagnostic. Compare B1 and B2 explicitly. |
| Guardrails and transfer | Short32 compliance at least 0.85 and Rep4 below 2% on every candidate model. Report each transfer model and any unevaluated cell. The extension of Short32 beyond the two II-E primary models is prospective. |

Use the same project metric definitions for all arms. When comparing the same prompt across seeds, pair the arms within each seed before averaging. Keep a separate record of uncertainty from prompt sampling and variation across seeds. Keep diagnostic normalization of empty outputs separate from benchmark scoring. Insufficient evidence, unmeasured guardrails or a failed criterion leave M3 in place. Only a formal amendment after prospective evaluation can replace it. Keep `test_unseen` (95 CoverageQA and 50 InfChat prompts) and `short_test_30` sealed throughout method selection.

## Appendix A. Ordinary KL and the choice of regularizer

**A.1 Constrained maximum entropy.** On a finite feasible space with strictly positive reference $R$, maximizing $\mathbb E_Q[A]-D_{\mathrm{KL}}(Q\parallel R)$ under $\mathbb E_Q[(F,D')]\le b$ has a unique primal law by compactness and strict concavity. Under strict feasibility, the dual is

$$
\min_{\beta, \lambda \ge 0} \left\{ \log \sum_{S \in \Omega} R(S) e^{A(S) - \beta F(S) - \lambda D'(S)} + \beta b_F + \lambda b_D \right\}
$$

For finite optimal multipliers the optimizer is proportional to $R(S)\exp(A(S)-\beta F(S)-\lambda D'(S))$. At a feasibility boundary, finite multipliers need not exist. For costs 0 and 1 and a zero upper budget, only a point mass at cost 0 is feasible. A positive reference requires the multiplier to diverge to achieve that law.

The dual Hessian is the covariance of the cost vector under the tilted law. Collinear costs can make it singular. On a stable active set with nonsingular covariance the derivative of active multipliers with respect to active budgets is the negative inverse of the corresponding covariance. An $O(kM)$ partition recursion for fixed prices additionally requires a factorized or suitably recursive reference and feasible family, with additive scores. Outer iterations add their own cost.

**A.2 Product weights under ordinary Gibbs tilting.** For $k=2$ and four ordered pre-boundary positions $1 < 2 < 3 < 4$, write $a_i = e_i \Lambda_i$ so $L(\{i, j\}) = a_i + c_i a_j$. The discrete cross-difference

$$
L(\{1,3\}) + L(\{2,4\}) - L(\{1,4\}) - L(\{2,3\}) = (c_1 - c_2)(a_3 - a_4)
$$

is nonzero when $c_1\ne c_2$ and $a_3\ne a_4$, for example $c=(1/2,1,1/2,1)$ with no old content. With $\lambda>0$ this rules out representing the loss tilt alone by a product of individual slot weights in general. It does not establish a complexity lower bound for all algorithms. The survival-weighted objective in §5 discounts future regularization and reward by the same factor, enabling a scalar Bellman value per position and remaining budget.

## Appendix B. Exact $O(kM)$ Lexicographic Minimum-Loss Anchor ($S_{\mathrm{lex}}$) & Point-Reference Repair

While `Certified SW-VCD` anchors to $S_{\mathrm{det}}$ to preserve direct comparison with `Strict TPP Det`, one can also compute the **exact minimum-modal-cost action among all minimum-occlusion actions** in $O(kM)$:

$$
S_{\mathrm{lex}} \in \arg\min_{S \in \Omega_t : L(S) = L_{\min}} F(S), \qquad L_{\min} \triangleq \min_{S \in \Omega_t} L(S).
$$

Notice this handles arbitrary $L_{\min} > 0$, unlike naive zero-loss filtering ($L(S)=0$). Maintain two suffix DP tables over $j \in \{1,\dots,n+1\}$, $b \in \{0,\dots,k\}$:

1. $C_{j,b}$: minimum unrestricted modal cost from suffix $I[j\dots n] \cup U$ taking $b$ slots (`min-plus` recursion $C_{j,b} = \min\{C_{j+1,b},\, \rho_{I[j]} + C_{j+1, b-1}\}$ over feasible branches, terminal $C_{n+1, b} = F(U_b)$ for $b \le |U|$).
2. $D_{j,b} = (L^*_{j,b}, F^*_{j,b})$: lexicographically minimum (loss, modal cost) pair over feasible choices, initialized at $D_{n+1, b} = (0, F(U_b))$ for $b \le |U|$.

For $j = n \dots 1$ and feasible $b$, compare the skip candidate $D_{j+1, b}$ against the take candidate ($i = I[j]$):

$$
\text{take}_{j,b} = \left( e_i \Lambda_i + c_i L^*_{j+1, b-1},\ \ \rho_i + \begin{cases} F^*_{j+1, b-1}, & c_i > 0, \\ C_{j+1, b-1}, & c_i = 0, \end{cases} \right)
$$

and set $D_{j,b} = \min_{\mathrm{lex}}(\text{skip}_{j,b}, \text{take}_{j,b})$. **The $c_i = 0$ switch to $C_{j+1, b-1}$ is essential:** once slot $i$ is a certain stop ($c_i = 0$), every suffix selection incurs identical zero downstream occlusion loss, so minimizing $F$ requires unrestricted $C_{j+1, b-1}$ rather than the loss-constrained $F^*_{j+1, b-1}$. Backtracking ties yields $S_{\mathrm{lex}}$ in $O(kM)$ time.

**Minimum TV repair.** For a point reference $S_{\mathrm{det}}$ with loss $L_0 > u \ge L_{\min}$, the minimum TV over distributions $Q$ satisfying $\mathbb{E}_Q[L] \le u$ equals $(L_0 - u)/(L_0 - L_{\min})$, achieved by shifting mass cleanly onto any $L_{\min}$-minimizer such as $S_{\mathrm{lex}}$ (with no entropy guarantee).

---

## Appendix C. Evidence for the derivations and implementation checks

From the repository root, run the following with Python 3 and PyYAML.

~~~sh
python3 docs/v3.4.2_acl2027_synchronized/check_sw_vcd_audit.py
~~~

The [independent check](check_sw_vcd_audit.py) reconstructs the §2.1 replay ratios and CoverageQA pair counts. Its synthetic component uses seed 20261215, $M=2,\ldots,7$, every $k=0,\ldots,M$ and 12 configurations per $(M,k)$ per score. It enumerates canonical subsets and stop or content outcomes for selected active slots. It checks immediate drift, loss, reference log partition, path normalization and the variational gap for the Bellman law and a random competing law.

| Score | Configurations | Maximum absolute error |
|---|---:|---:|
| Shannon | 396 | $1.07\times10^{-14}$ |
| Gini | 396 | $1.95\times10^{-14}$ |

These tests use synthetic inputs and do not evaluate a deployed sampler or prove downstream benefits. For provenance, the earlier draft reported 756 Bellman cases, 360 monotonicity solves and 280 lexicographic cases. The linked script does not reproduce those historical suites. Keep those counts separate from the 792 checks above.

**Before model evaluation**

- Verify MASK exclusion, vocabulary and stop IDs, deterministic tie policy, actual ranking support, sampling support near the top-p cutoff, conditional score units and behavior when $c_i=0$.
- Exercise empty and full actions, all-fillers, zero-survival continuations, identical logits, simultaneous stops and hidden positions. Compare branch probabilities, expected costs, mixture constraints and samples against enumeration. Stress log-space operations at $L=128,\beta=10$.
- Test a second write within a block that hides an old in-block token, a boundary in a completed block and an active-block sentinel with no global stop. Verify the prediction-change identity on a fixed domain and skip transitions across block boundaries.
- Confirm M3 recovery with Gini gain alone on the full PL15 pair space, the A1/B2 equality with zero old scores, and equality of the two regularizers at zero active hazard. Verify position/token stream separation and actual per-task NFE.
- Enforce an explicit split allowlist before loading any benchmark records. Reject sealed test IDs throughout Stage II-F and record split, code revision, model revision, seeds and settings for every comparison.
