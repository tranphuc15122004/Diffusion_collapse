# Which Answers Remain Reachable? Disentangling Decoding-Time Homogenization in Diffusion Language Models

> **Document Format:** Scannable Paper-Structured Technical Blueprint (`Bullet-List Edition`, `V3.3 FINAL`)  
> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)  
> **Status:** **§1–§3 (Phase A Diagnosis) Complete & Verified** | **§4 (Phase B Method) = Locked Design Direction** | **`0 / 145` items touched from `test_unseen`** ([SPLIT_MANIFEST.json](SPLIT_MANIFEST.json))  
> **Visual & Audit Companion:** `7` `300 DPI` Figures (`./figures/fig1..fig7_v33.png`) | [PHASE_A_FINAL_REPORT.md](PHASE_A_FINAL_REPORT.md) | [PROBLEM_SCOPE_V3.3_FINAL.md](PROBLEM_SCOPE_V3.3_FINAL.md)

---

## TL;DR

- **Core Phenomenon:** Even under **fixed weights**, discrete diffusion language models (`Dream-7B-Inst`, `LLaDA-8B-Inst`) lose valid answer breadth across repeated independent queries through **two orthogonal decoding bottlenecks**:
  1. **When to Commit `<eos>` (Usable Yield):** Prompt-embedding noise (`TAPS`) collapses `Dream` into empty pos-0 `<eos>` outputs (`74–96/160`, triggered by a `>110×` probability spike at exact onset step $s^\star$), whereas blind `<eos>` blocking (`const05` / `ON+ON`) destroys short-answer compliance (`0.005–0.141`) and causes 4-gram loops (`4.4%–7.0%`).
  2. **What Order to Unmask (Reachability Ceiling):** Time-scheduled stop scaling (`EOSER`, `C10`) cleanly eliminates empty outputs (`0/160`), yet deterministic confidence ordering still traps `LLaDA` inside a hard reachability plateau (`22` groups at $K=32$ vs. `45` identical-weight stochastic ordering and `86` `Llama-3.1-8B-Inst`).
- **Causal Proof & Design Hypothesis:** Causal interventions across 30 prompts (`40/40` early-`<eos>` incidence) confirm bidirectional `<eos>` spillover on open-ended prompts and `LLaDA CovQA` yet show stop suppression alone cannot unlock breadth. Whether pairing **State-Aware Stopping (`SAS`)** with **Calibrated Order Exploration (`COE`)**—and isolating pure non-stop order stochasticity under fixed `<eos>`—recovers breadth at matched compute against stand-alone **`EOSER` (`C10`)** is tested in [PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md).

---

## Abstract *(Structured Summary)*

- **Research Question:** When queried independently $K$ times on underspecified factual (`CoverageQA`) or open-ended (`Infinity-Chat`) prompts, how many distinct, valid answers remain reachable in discrete diffusion LMs (`Dream-7B`, `LLaDA-8B`) under fixed weights—and why do recent 2025–2026 decoders fail to recover breadth?
- **Symmetric, Audited Protocol (`Native BF16`):**
  - Anchors `Dream-7B-Inst` and `LLaDA-8B-Inst` three ways: (1) alternative decoders on the exact same weights, (2) all 4 parameter-matched `Base` checkpoints, and (3) `Qwen2.5-7B-Inst` / `Llama-3.1-8B-Inst` AR references on frozen `val_unseen` (`40q`) and `short_suite` (`24q`).
  - Audited across 4 objective tiers (`E6 V2`): `0.53%` max cross-family matcher sensitivity, `0/76` `DeBERTa-v3-large` NLI missed synonyms, and cross-embedder rank agreement $\rho = 0.919\text{--}0.981$ (`Contriever` & `E5-large-v2` vs. `BGE-M3`).
- **Two Sharply Distinct Failure Mechanisms:**
  - **Finding 1 (`TAPS` Yield Collapse on `Dream`):** At exact `TAPS` activation ($s^\star = 4$ for $T=32$; $s^\star = 7$ for $T=64$), even $\sigma=0.05$ spikes $P(\text{stop}@0)$ by `>110×–186×` (`0.005 → 0.574`), yielding `74–96/160` empties alone (`41–50/160` with `EOSER`). A single-position veto (`--forbid-stop-at-pos0`) eliminates collapse (`74 → 0`, recovering `7 → 22` groups, $p_{\text{holm}} = 0.032$).
  - **Finding 2 (`LLaDA` Hard Reachability Ceiling vs. `Dream` Yield Lag):** Stand-alone `EOSER` (`C10`) removes empties (`0/160`) and preserves short compliance (`0.875–0.917`), yet across $K=8 \to 32$ and 4 exchangeable seeds, `LLaDA` (`EOSER ± TAPS`) stalls at `17–18` ($K=8$) and `22` ($K=32$) groups—half of identical-weight stochastic ordering (`28 → 45`, $p = 0.035$ at matched hits) and a quarter of `Llama-AR` (`43 → 86`)—while `Dream` catches up completely (`30 vs. 30` at $K=32$).
- **Spillover & Method Blueprint:** Matched-state `<eos>` interventions (`30` prompts; `40/40` incidence) prove bidirectional spillover (`+0.22` to `+0.56` nearby $P_{\text{EOS}}$) yet confirm stop-blocking alone induces loops/overshoot without expanding breadth. Phase B therefore anchors on **`C10` (`TAPS=off`)** and tests **State-Aware Stopping (`SAS`) × Calibrated Order Exploration (`COE`)** at matched NFE.

---

## 1. Introduction *(Why This Problem Matters & Paper Narrative)*

![Figure 5: Two Orthogonal Decoding-Time Bottlenecks & Phase B Method Direction](./figures/fig5_two_bottleneck_overview_v33.png)

- **Core Problem (ACL 2027 Special Theme):**
  - Deployed LLMs must preserve multiple valid perspectives and factual answers across repeated queries, not just optimize top-1 accuracy.
  - On unseen `CoverageQA`, instruction tuning narrows AR models (`Qwen2.5-7B Base 50 → Inst 32`, $p_{\text{holm}} = 0.037$; `Llama-3.1-8B Base 56 → Inst 43`).
  - **Crucial dLLM Difference:** Masked dLLMs (`Dream-7B`, `LLaDA-8B`) denoise tokens in arbitrary order with bidirectional attention—so **decoding rules alone** (even before post-training, at `Base` weights!) bottleneck reachability (`Dream-Base C00 = 17`, `LLaDA-Base C00 = 21` vs. `Llama-Base = 56` at identical `83` valid hits).
- **Two Separable Decoding Decisions (Figure 5):**
  - **Decision 1 — When to Commit `<eos>`:** Governs **usable-answer yield** (avoiding empty pos-0 `<eos>` and `<12w` stubs) vs. length overshoot and trailing 4-gram loops (`Rep4`).
  - **Decision 2 — In What Order to Unmask:** Governs **within-valid mode reachability** (preventing deterministic confidence ordering from collapsing 32 draws onto 1–2 answers).
- **Why Existing Audits Misdiagnose dLLMs:**
  - Asymmetric trajectory filters hide failure modes (`Trap A`).
  - Single-metric diversity (`CondDissim`) without yield decomposition misses empty-draw starvation.
  - Conflating `EOSER` and `TAPS` misattributes `Dream`'s pos-0 collapse (`C11`) to stop scaling instead of prompt-embedding noise (`C01`).
- **Four Locked Contributions (`§3 Verified + §4 Planned`):**
  1. **Unbiased Multi-Tier Protocol (`C0`, §3.1):** 4-matcher sensitivity (`0.53%`), alias-free counts, `DeBERTa` NLI (`0/76` missed synonyms), and 3 embedder families ($\rho = 0.919\text{--}0.981$).
  2. **Causal Proof of `TAPS` Pos-0 Collapse (`C1`, §3.2):** Full $2\times 2$ (`EOSER × TAPS`), $\sigma/\gamma_{\min}$ sweeps, exact step-$s^\star$ logit probe (`>110×` $P(\text{stop}@0)$), and causal pos-0 veto (`74 → 0` empties).
  3. **Yield Lag vs. Hard Reachability Ceiling (`C4`, §3.3):** $K=8 \to 32$ trajectories + equal-hit rarefaction + 4-seed non-overlap + all 4 `Base` checkpoints separate `Dream` (yield lag) from `LLaDA` (hard ceiling despite latent weight breadth).
  4. **Bidirectional Spillover & Method Blueprint (`C2+C3 → C5`, §3.4–§4):** Matched-state `<eos>` interventions across 30 prompts + locked `2×2` Phase B blueprint (**`SAS × COE`**) evaluated strictly against **`C10`** before unlocking sealed `test_unseen` (`145q`).

---

## 2. Related Work *(Methodological Positioning — 26 Verified Papers)*

- **Cluster 1 — Epistemic Diversity & Homogenization (`ACL 2027 Theme`):**
  - *Behavioral/Evaluative Foundations:* Sourati et al. (`arXiv:2508.01491`), Rios-Sialer (`arXiv:2601.06116`), Wright et al. (EMNLP 2026, `arXiv:2510.04226` factual claim diversity), **Infinity-Chat** (`arXiv:2510.22954`, *Artificial Hivemind*), and **SimpleStrat / CoverageQA** (Wong et al., multi-answer epistemic recall).
  - *Direct Methodological Parallel:* `arXiv:2604.16027` (`OLMo 3` AR post-training) separates *invalid-filtering diversity loss* from *within-valid concentration*. **Our boundary:** we bring this yield-vs.-concentration decomposition to **fixed-weight decoding decisions** in dLLMs with 3-way anchoring (`Instruct` samplers + `Base` + `AR`).
- **Cluster 2 — Termination, `<eos>` Overflow & Length Control in dLLMs:**
  - *Training-Time Mitigations:* **Rainbow Padding** (ICLR 2026, `arXiv:2510.03680`) diagnoses `<eos>` overflow and backward `<eos>` propagation and fixes them via cyclic padding in SFT/LoRA; **VoidPadding** (`arXiv:2606.17999`) separates `[VOID]` padding at training time. **Our increment:** training-free, matched-state bidirectional fork probes across both open-ended and factual QA (`40/40` incidence).
  - *Training-Free Length/Stop Decoders:* **EOSER** (`arXiv:2509.23924`) uses time-scheduled `<eos>` down-weighting; **DAEDAL** (ICLR 2026) expands canvases dynamically; **LR-DLLM** (`arXiv:2602.07546`) and **Survival-Guided Length Control** (EMNLP 2026, `arXiv:2608.26374`) adjust length confidence/horizon. **Our finding:** even clean stand-alone `EOSER` (`C10`) leaves `Dream Rep4 = 6.43%` and `LLaDA` stuck at `17–18` `CovQA` groups.
- **Cluster 3 — Exploration, Unmasking Order & Parallel Denoising:**
  - *Direct Experimental Comparators:* **TAPS** (NeurIPS 2026, `arXiv:2601.22629`) adds time-annealed prompt perturbations (proven in §3.2 to trigger `Dream` pos-0 collapse); **TPP / EGI** (`arXiv:2609.34509`) expose confidence-filtering tradeoffs (tested on `fm4_30`); **Explicit LTR** controls for sequential order (distinct from hybrid **Fork-dLLM**, `arXiv:2609.39859`).
  - *Explicit Credit & Comparators:* We credit **Who Gets Unmasked? (`FFS`)** (`arXiv:2610.24795`) for demonstrating sampler-induced bias on `Dream` and `LLaDA` first; we complement `FFS` by separating empty yield collapse from within-valid group ceiling. In Phase B/C, **`RPD`** (`arXiv:2609.36452`) is an explicit baseline if prefix entropy gates stopping, and **`ReMDM`** (`arXiv:2503.00307`; NeurIPS 2026 *Confidence Remasking* `arXiv:2606.12232`) is reserved for Phase C.
  - *Out-of-Scope Boundaries:* We stay strictly **`i.i.d.` single-sample** under fixed weights—distinct from cross-batch coupled repulsion (**Self-Repulsive Sampling**, `arXiv:2609.39560`; **SAKE**, ICML 2026, `arXiv:2608.00024`), multi-pass MH (**IMH**, COLM 2026, `arXiv:2604.00375`), or RL reasoning (**Flexibility Trap**, ICML 2026, `arXiv:2601.15165`).

---

## 3. Empirical Diagnosis & Preliminary Analysis *(Phase A Verified)*

### 3.1 Experimental Setup, Formal Metrics & Objective 4-Tier Audit (`C0`)

- **Checkpoints & Precision (`Native BF16` on `NVIDIA A100-SXM4`):**
  - *dLLMs:* `Dream-v0-Instruct-7B`, `Dream-v0-Base-7B`, `LLaDA-8B-Instruct`, `LLaDA-8B-Base` ($T = L/2$ primary, $T = L$ robustness).
  - *AR References:* `Qwen2.5-7B-Instruct` / `Base`, `Llama-3.1-8B-Instruct` / `Base` ($T = 1.0$).
- **Strict Split Governance ([SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)):**
  - **`val_unseen` ($40q$):** $20$ `CoverageQA` ($L=64, T=32$ primary / $T=64$ sensitivity, $K=8 \to 32$) + $20$ `Infinity-Chat` ($L=128, T=64$ primary / $T=128$ sensitivity, $K=8$). *(Note: Phase A dLLMs ran at `temperature=0.6` vs. AR references at `temperature=1.0`; matched-temperature controls at both `0.6` and `1.0` are locked in Card 1 of [PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md).)*
  - **`short_suite` ($24q, K=8$):** Concise single-line/single-entity constraints (catches length-inflation cheats).
  - **`test_unseen` ($145q = 95$ `CovQA` $+ 50$ `InfChat`):** **`0` leaked items** across all 42 Phase B0 runs; locked strictly until Phase C.
- **Core Decomposition Metrics:**
  - *Factual Reachability (`CoverageQA`):* `Cov Empty` (/160), `Cov Hits` (/160), `Cov Groups`, Normalized Recall $\mathrm{NR@K}$, and **prompt-matched equal-hit rarefaction** (5,000 subsamples of $\min(h_A(q), h_B(q))$ valid hits per prompt).
  - *Open-Ended Valid Diversity (`Infinity-Chat`):* $\mathrm{SymValidPair} = \mathrm{ValidPairFrac}_{\text{clean}} \times \mathrm{CondDissim}$, using identical text-only cleanliness filters (`SymClean%`) for AR and dLLMs and `BAAI/bge-m3` cosine dissimilarity.
  - *Guardrails & Stats:* `Rep4%` ($<2\%$), `Short<12w`, `GeoPPL` (`Mistral-7B-v0.3`), `ShortComp` ($\ge 85\%$); `5,000` bootstrap + paired permutation tests with Holm-Bonferroni correction ($p_{\text{holm}}$).

![Figure 6: E2 Hyperparameter Sweeps and E6 V2 4-Tier Objective Verification Audit](./figures/fig6_e2_sweep_and_e6_audit_v33.png)

- **Why We Know the Metrics Are Unbiased (`E6 V2`, Figure 6B):**
  - **Tier 1 (4-Matcher Invariance + Alias-Free Count):** Across `StrictExact_NFKD`, `Default_CovQA`, `Relaxed_Canonical`, and `Fuzzy_TokenF1_080`, max $|\text{Strict} - \text{Default}|$ gap in `NR@8` is **`0.0053` (`0.53%`)**. `LLaDA C11` ($T=L$) scores **`17/17/17/17`** vs. `const05 = 28/28/28/28` vs. `Llama-AR = 42/43/42/42`. Even *without any ground-truth alias dictionary* (`UniqueNormAnswers`), the exact $2.5\times$ collapse persists (`34` vs. `56` vs. `86`).
  - **Tier 2 (`DeBERTa-v3-large` NLI):** Finds **`0/76`** ($T=L/2$) and **`0/63`** ($T=L$) missed valid synonyms in `LLaDA C11` unmatched outputs, and confirms `InfChat NLI-Distinct Idea Clusters` (`Llama-AR 5.80 [4.60, 6.90]` vs. `LLaDA C00 3.20 / C11 4.50`).
  - **Tier 4 (Cross-Embedder Invariance across All 30 Runs):** `BAAI/bge-m3` ranks correlate near-perfectly with two unrelated encoder families: **`intfloat/e5-large-v2` ($\rho = 0.9813$, $p < 10^{-20}$)** and **`facebook/contriever` ($\rho = 0.9190$, $p < 10^{-12}$)**.
  - **Tier 3 (`Mistral-7B-Instruct-v0.3`, Honest Auxiliary Disclosure):** Scored `9/12` (`75.0%`) on the adversarial trap gate (failing 3 trap items), so it is reported strictly as auxiliary (`0/50` missed `LLaDA` answers); blind dual-annotator human evaluation remains locked for Phase C (`145q`).

---

### 3.2 Finding 1: `TAPS` Prompt Perturbation Causes Pos-0 `<eos>` Yield Collapse on `Dream` (`C1`, `E1–E3`)

![Figure 1: Complete Base-to-Instruct Yield vs. Reachability across Both Families](./figures/fig1_yield_vs_reachability_v33.png)

- **Key Takeaways from Full $2\times 2$ (`C00, C01, C10, C11`, Figure 1 & Table 1):**
  - **Stand-alone `EOSER` (`C10`) NEVER causes empty collapse:** `0 / 160` empty draws on both `Dream` (`22` groups) and `LLaDA` (`17–18` groups), while restoring `short_suite` compliance (`0.875` Dream, `0.917` LLaDA).
  - **Adding `TAPS` (`C01` or `C11`) collapses `Dream` yield:** `Dream C01` hits **`74–96 / 160` empties** (`7 / 6` groups, `short_suite 0.635`); `Dream C11` hits **`41–50 / 160` empties** (`C11 − C10` empty rate: $+0.256 / +0.313$, $p_{\text{holm}} = 0.0320 / 0.0374$). `LLaDA` stays essentially empty-free (`0–2 / 160`).
  - **Lowering `sigma` does NOT cure `Dream` (`E2`, Figure 6A):** Across $\sigma \in \{0.05, 0.10, 0.20, 0.30\}$, `Dream C01` stays pinned at `74/160` empty (`7` groups) even though individual non-empty outputs shift (`14–20/160` diffs), and `Dream C11` stays at `39–52/160` empty.

![Figure 2: Exact TAPS-Onset Logit Flip at Step s*, Sigma Invariance & Pos-0 Veto Recovery](./figures/fig2_taps_onset_and_veto_v33.png)

- **Causal Proof (`E3`, Figure 2A–B):**
  - **Smoking Gun at Exact `TAPS` Onset ($s^\star = 4$ at $T=32$; $s^\star = 7$ at $T=64$):** Probing the identical pre-onset canvas ($160$ draws) shows that turning on `TAPS` at just $\sigma = 0.05$ ($4\times$ below default!) spikes $P(\text{stop}@\text{pos }0)$ by **`>110×–186×`** (`0.0052 → 0.5740` at $T=32$; `0.0038 → 0.7083` at $T=64$) and flips position-0 logit margin by **`-10.1` to `-17.1` units** (`+6.98 → -3.11/-4.62`; `+6.92 → -4.09/-10.19`).
  - **Direct Causal Rescue (`--forbid-stop-at-pos0`):** Blocking stop tokens strictly at position 0 cuts `Dream C01` empties **`74/160 → 0/160`** ($p_{\text{holm}} = 0.0320$, boosting groups **`7 → 22`, `+3.1×`**) and cuts `Dream C11` empties **`41/160 → 6/160`** ($p_{\text{holm}} = 0.0320$).

**Table 1: Key Phase A Diagnostic Numbers on `val_unseen` (`40q`) & `short_suite` (`24q`, `Native BF16`, $K=8$).**

| Configuration (`T=L/2 / T=L`) | `Cov Empty` | `Cov Hits` | `Cov Grps` | `SymClean%` | `CondDissim` | **`SymValidPair`** | `Short<12w` | `Rep4%` | `ShortComp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream-Base` (`C00`) / `Dream-Inst C00` | 0 / 0 | 92 / 94 | **17 / 25** | 0.875 / 0.806 | 0.168 / 0.103 | **0.133 / 0.082** | 0.319 / 0.650 | 0.022 / 0.007 | — / **0.917** |
| `Dream-Inst C01 (TAPS)` | **74 / 96** | 53 / 48 | **7 / 6** | 0.350 / 0.350 | 0.053 / 0.057 | **0.018 / 0.020** | 0.919 / 0.912 | 0.000 / 0.000 | 0.635 |
| **`Dream-Inst C10 (EOSER Control)`** | **0 / 0** | 105 / 103 | **22 / 22** | 0.800 / 0.850 | 0.136 / 0.108 | **0.100 / 0.088** | 0.306 / 0.269 | **0.064 / 0.036** | **0.875** |
| `Dream-Inst C11` / `ON+ON` | 41 / 0 | 69 / 92 | **18 / 34** | 0.787 / 0.781 | 0.210 / 0.181 | **0.139 / 0.092** | 0.438 / 0.019 | 0.070 / 0.058 | 0.604 / **0.115** |
| `Qwen2.5-7B-Inst AR` / `Base AR` | 0 / 0 | 105 / 109 | **32 / 50** | 0.988 / 0.994 | 0.153 / 0.246 | **0.149 / 0.244** | 0.150 / 0.188 | 0.002 / 0.001 | **0.995** / — |
| `LLaDA-Base` (`C00`) / `LLaDA-Inst C00` | 0 / 0 | 83 / 99 | **21 / 22** | 0.850 / 0.787 | 0.148 / 0.097 | **0.123 / 0.062** | 0.356 / 0.681 | 0.042 / 0.001 | — / **1.000** |
| **`LLaDA-Inst C10 (EOSER)`** / `C11` | **0 / 0** | 81 / 84 | **17 / 17** | 0.844 / 0.838 | 0.122 / 0.122 | **0.096 / 0.096** | 0.212 / 0.225 | **0.022 / 0.027** | **0.917** / 0.865 |
| `LLaDA-Inst const05` (same wts) | 0 | 96 | **28** | 0.656 | 0.145 | **0.051** | 0.000 | 0.051 | **0.005** |
| `Llama-3.1-8B-Inst AR` / `Base AR` | 0 / 0 | 85 / 83 | **43 / 56** | 0.981 / 0.756 | 0.181 / 0.383 | **0.178 / 0.220** | 0.081 / 0.338 | 0.005 / 0.178 | **0.865** / — |

*(Full 30-row table with `DAEDAL`, `Explicit LTR`, `C01 LLaDA`, and `GeoPPL` is recorded in [PHASE_A_FINAL_REPORT.md](PHASE_A_FINAL_REPORT.md).)*

---

### 3.3 Finding 2: Yield Lag on `Dream` vs. Hard Reachability Ceiling on `LLaDA` (`C4`, `E4 + E5 + E8`)

![Figure 3: Reachability Scaling K=8 to K=32, 4-Seed Stability & Equal-Hit Rarefaction](./figures/fig3_k_scaling_rarefaction_v33.png)

- **$K = 8 \to 32$ Scaling Cleanly Separates the Two dLLMs (`E5`, Figure 3A):**
  - **`Dream` suffers Yield Lag:** `Dream C11` trails `Dream C00` at $K=8$ (`16.1` vs. `22.8`) due to empty draws (`167/640`), yet **catches up completely by $K=32$ (`30.0` vs. `30.0`)**—and shows zero equal-hit gap (`16.0` vs. `15.0`, $p = 0.747$).
  - **`LLaDA` hits a Hard Reachability Ceiling:** With **`0 / 640` empties**, `LLaDA C11` plateaus at **`22.0` groups ($K=32$)**—never reaching even the $K=8$ score of identical-weight stochastic ordering (`const05`: `28.8 → 45.0`, **$>2\times$**) or `Llama-AR` (`45.7 → 86.0`, **$4\times$**).
- **Equal-Hit Rarefaction & 4-Seed Non-Overlap (`E5 + E8`, Figure 3B):**
  - Subsampling identical prompt-matched valid hits confirms a sharp deficit for `LLaDA C11`: **`17.0` vs. `34.0`** vs. `Llama-AR` ($p = 0.0100$, `71` matched hits) and **`17.0` vs. `26.0`** vs. identical-weight `LLaDA const05` ($p = 0.0348$, `89` matched hits).
  - Across **4 exchangeable $K=8$ seeds (`chunks 0..3`, `bsz=8`)**, distributions have **zero overlap**: `LLaDA C11 = [17, 20, 16, 15]` vs. `LLaDA const05 = [28, 30, 27, 29]` vs. `Llama-AR = [43, 49, 52, 43]`.
  - Sweeping `EOSER` $\gamma_{\min} \in \{0.2, 0.4, 0.6, 0.8\}$ (`E2`, Figure 6A) leaves `LLaDA C10` locked at **`16–17` groups**.
- **Three-Way `Base` vs. `Instruct` Anchoring (`E4`, Figure 1):**
  - Deterministic confidence decoding already compresses **`Base` dLLMs** (`Dream-Base C00 = 17`, `LLaDA-Base C00 = 21` vs. `Llama-Base = 56` at equal `83` hits!).
  - Yet fixed **`Instruct` weights still encode huge latent breadth** (`Dream DAEDAL/ON+ON = 34`, `LLaDA const05 = 28 / K=32: 45`)—proving the bottleneck is **decoding order + termination**, not missing weight knowledge.

---

### 3.4 Finding 3: Early-`<eos>` Spillover, Why Stop Suppression Alone Fails & Verbatim Examples (`C2 + C3`, `E7`)

![Figure 4: Bidirectional EOS Spillover & Baseline Tradeoff Landscape](./figures/fig4_causal_eos_and_landscape_v33.png)

- **Universal Early-`<eos>` Incidence (`E7`):** Across all `40 / 40` (`100%`) `val_unseen` prompts under `entropy` (`seed=42`), both `Dream` (median step `2.0–2.5`) and `LLaDA` (median step `1.0–2.0`) hit an early `<eos>` candidate state.
- **Bidirectional Spillover Across Tasks (`WS-3 + E7`, Figure 4A):** Committing one early `<eos>` at $i^\star$ immediately increases next-step $P_{\text{EOS}}$ on neighboring masked positions on **both sides** before decaying toward zero beyond `64` tokens:
  - *`Infinity-Chat` ($1\text{--}4$ tok `A−B` Prefix / Suffix):* **`+0.522 / +0.563`** (`Dream`), **`+0.224 / +0.274`** (`LLaDA`).
  - *`CoverageQA` (`E7`, $1\text{--}4$ tok):* **`+0.415 / +0.243`** (`LLaDA`, 95% CIs strictly $>0$). On `Dream`, early `<eos>` lands on the right canvas edge $i^\star = 63$ (`15/15` prompts, no suffix positions), where matched-mask `A−B` is negative across prefix bins (`-0.134`, `-0.182`, `-0.061`) and only lexical-override `A−C` at `1–4` is `+0.142` (`5–16` is `-0.083`); thus positive `A−B` bidirectional spillover is established on `Infinity-Chat` (both models) and `LLaDA CovQA`.
- **Why Suppressing `<eos>` Alone Fails (`C3`, Figure 4B):**
  - *Single-step lexical override (`Branch C`):* Clears `<12w` stubs on `InfChat` (`66.7%/55.0% → 0%`), yet triggers cutoffs (`28.3%–50.0%`) and `10×` `Rep4` (`0.44% → 4.73%` `LLaDA`); on `CovQA`, inflates `ActLen` (`6.3→27.9` `LLaDA`, `1.3→26.5` `Dream`) while leaving groups flat (`16→18` / `20→18`).
  - *Blind hard blocking (`ON+ON`, `const05`):* Unlocks `CovQA` (`27–34` groups) only by destroying `short_suite` (`0.005–0.141`) and blowing `Rep4` (`4.4%–7.0%`).
  - *Stand-alone `EOSER` (`C10`):* Best clean fixed-canvas baseline (`0` empty, `short_suite 0.875/0.917`), **yet still violates `Rep4 < 2%`** on `Dream` (`0.0643`, $p_{\text{holm}} = 0.0336$) and keeps `LLaDA` narrow (`17–18` groups, `InfChat SVP = 0.069–0.096`, $p_{\text{holm}} \le 0.0374$).
  - *Variable-length `DAEDAL` nuance:* `Dream DAEDAL` avoids empty collapse (`0/160`), reaches `34` `CovQA` groups (`Rep4 = 1.69%`, `short_suite = 0.911`), yet still trails on open-ended `Infinity-Chat` (`SymValidPair = 0.074`, `Short<12w = 45.0%`); `LLaDA DAEDAL` stays narrow on both `CovQA` (`24` groups) and `InfChat` (`0.090`).
  - *`C11` vs. `const05` Attribution Caveat:* `LLaDA const05` (`45` groups at $K=32$) differs from `C11` (`22` groups) across 4 variables (`alg`, `NFE`, `EOS` rule, `alg_temp`). It demonstrates latent weight breadth; isolating pure commitment-order stochasticity (`TAPS=0`, fixed `<eos>` commits, matched `NFE=32`) across full-canvas and block diffusion checkpoints is tested in **Card 2** ([PHASE_B_ORDER_CONTROL_RUNBOOK.md](PHASE_B_ORDER_CONTROL_RUNBOOK.md)).

![Figure 7: Verbatim Empirical Examples from val_unseen and short_suite Outputs](./figures/fig7_qualitative_showcase_v33.png)

- **Reading the Verbatim Examples (Figure 7):**
  - **Example 1 (`covqa_038` — *Euro & IFC country*):** `Dream C01` collapses `8/8` to `""`, while `--forbid-stop-at-pos0` immediately recovers `Ireland, Belgium, Germany, Italy`. Meanwhile `LLaDA C11` produces `0` empties across **32 draws**, yet emits `'Germany'` `31` times and `'Italy'` `1` time—while identical-weight `const05` reaches `5` countries and `Llama-AR` reaches `11`!
  - **Example 2 (`infchat_002` — *Wedding vow verse*):** `Dream C00` emits `""`; `Dream C10` (`EOSER`) loops `"I do, I do, I do..."`; `LLaDA C10` stops prematurely on a broken preamble stub (`"...wedding vow vow:\n\u200b"`), whereas `LLaDA const05` & `Qwen-AR` write fluent verses.
  - **Example 3 (`short_ent_01` — *"chemical symbol for gold"*):** `C10` outputs `"Au"` cleanly (`0.875–0.917`), whereas blind blocking (`const05`) babbles 60+ words and loops (`ShortComp = 0.005`).

---

## 4. Method Direction: State-Aware Stopping + Calibrated Order Exploration *(Phase B Blueprint)*

> **Status:** Locked methodological specification derived from §3 (`D1–D4`). Not yet executed; benchmarked cleanly against **stand-alone `C10` (`TAPS = off`)** at matched NFE (`T = L/2` primary, `T = L` robustness) before touching `test_unseen` (`145q`).

- **Diagnostic Rules Driving Design:**
  - `D1`: Drop `TAPS` prompt noise (`Dream` pos-0 collapse).
  - `D2`: Anchor against stand-alone `C10` (cleanest empty-free baseline).
  - `D3`: Time-only $\gamma(t)$ cannot simultaneously avoid short stubs and long `Rep4` loops.
  - `D4`: Deterministic order locks `LLaDA` reachability; exploration is required.
- **Mechanism 1 — State-Aware Stopping (`SAS`):** Replace time-only $\gamma(t)$ with canvas-state-conditioned $\tilde{c}_i^{(t)} = \gamma_{\text{SAS}}(t, i, \mathbf{s}_t)\cdot c_i^{(t)}$ (zero extra NFE):
  - **Pos-0 & Prefix-Existence Guard:** Set $\gamma_{\text{SAS}} = 0$ at $i=0$ and while no lexical prefix exists (eliminating empty collapse without hurting valid short answers).
  - **Syntactic/Content Closure Release:** Permit `<eos>` once the committed prefix $[0, i)$ satisfies content & closure signals—stopping `short_suite` cleanly (`>= 85%`) while cutting trailing `Rep4` loops (`6.43% → <2%`).
  - **Causal Attribution Controls:** Include a **within-step shuffled-state control** (same marginal $\gamma$ distribution at fixed $t$, detached from $\mathbf{s}_t$) + direct **`RPD` comparator** if prefix entropy is used.
- **Mechanism 2 — Non-Corrupting Calibrated Order Exploration (`COE`):** Break `LLaDA`'s 22-group deterministic ceiling via $\tilde{u}_i^{(t)} = \text{score}(p_\theta(\cdot \mid \mathbf{x}_t)_i) + \tau_{\text{ord}}(t, \mathbf{s}_t)\,\epsilon_i$:
  - **Early Semantic Branching, Late Coherent Infill:** Apply $\tau_{\text{ord}} > 0$ only on **early/mid high-uncertainty fork positions** so trajectories explore distinct answers (`22 → const05 45` breadth), then anneal $\tau_{\text{ord}} \to 0$ late so grammar stays fluent.
  - **Stop-Decoupled Selection:** Perturb unmasking order strictly among non-stop candidates so order noise never amplifies premature `<eos>`.
- **Planned Phase B $2 \times 2$ Ablation & Gate B (Required to Unlock Phase C `test_unseen 145q`):**
  - Run `M00 (C10)` vs. `M10 (SAS only)` vs. `M01 (COE only)` vs. `M11 (SAS + COE)` on both `Dream-7B-Inst` and `LLaDA-8B-Inst`.
  - **Pass Gate B:** (1) `InfChat SymValidPair` 95% lower CI of `(Method − C10) > 0`; (2) `CovQA` non-inferiority vs. AR ($\text{lower CI } \Delta\mathrm{NR@8} > -0.025$) + higher `Cov Groups`/rarefaction; (3) full 95% CI inside `Rep4 < 0.02`, `SpuriousRefusal <= 0.05`, `SymClean% >= 0.85`, `ShortComp >= 0.85` (verified on a new held-out short slice).
  - **Phase C One-Shot Evaluation:** Evaluate on sealed `test_unseen` (`145q`) against `C00`, `C10`, `DAEDAL`, `RPD`, `ReMDM-cap`, `Base`, and `AR` + **external blind dual-annotator human audit**.

---

## Limitations, Reproducibility & References

- **Honest Scope & Limitations:**
  - *Sample Size:* Phase A uses `val_unseen` ($n=20$/task) + `short_suite` ($24q$); final statistical generalization is explicitly reserved for sealed `test_unseen` (`145q`) in Phase C.
  - *Auxiliary LLM Judge (`E6-T3`):* `Mistral-7B-Instruct-v0.3` scored `9/12` (`75%`) on adversarial traps and is treated solely as auxiliary; Tiers 1/2/4 passed strictly and blind human evaluation runs in Phase C.
  - *Fixed-Weight `i.i.d.` Boundary:* Coupled batch repulsion (`SR`) and training-time padding (`Rainbow`, `VoidPadding`) are complementary rather than contradicted.
- **Reproducibility:** Native `BF16` (`FP32` stats), `28/28` unit tests passing, `0` leaked `test_unseen` items, `~3.0` recorded `A100` suite hours in `results/phase_b0/`.
- **Verified Cited Literature (26 Papers, Zero Fabricated Entries):**
  - *Backbones & Benchmarks:* `Dream-7B` (`arXiv:2508.15487`), `LLaDA-8B` (`arXiv:2502.09992`), `Infinity-Chat` (`arXiv:2510.22954`), `SimpleStrat / CoverageQA` (Wong et al. — *exact BibTeX key to fetch before final LaTeX build*).
  - *Homogenization & Knowledge Collapse:* Sourati et al. (`arXiv:2508.01491`), Wright et al. (EMNLP 2026, `arXiv:2510.04226`), Rios-Sialer (`arXiv:2601.06116`), Post-Training Collapse (`arXiv:2604.16027`).
  - *Termination & Length:* `Rainbow Padding` (ICLR 2026, `arXiv:2510.03680`), `VoidPadding` (`arXiv:2606.17999`), `EOSER` (`arXiv:2509.23924`), `DAEDAL` (ICLR 2026), `LR-DLLM` (`arXiv:2602.07546`), `Survival-Guided Length` (EMNLP 2026, `arXiv:2608.26374`).
  - *Order, Exploration & Remasking:* `TAPS` (NeurIPS 2026, `arXiv:2601.22629`), `FFS` (`arXiv:2610.24795`), `RPD` (`arXiv:2609.36452`), `TPP/EGI` (`arXiv:2609.34509`), `Fork-dLLM` (`arXiv:2609.39859`), `Flexibility Trap` (ICML 2026, `arXiv:2601.15165`), `Correct Sampler` (ICML 2026, `arXiv:2602.19619`), `IMH` (COLM 2026, `arXiv:2604.00375`), `SAKE` (ICML 2026, `arXiv:2608.00024`), `Self-Repulsive` (`arXiv:2609.39560`), `ReMDM` (`arXiv:2503.00307`), `Confidence Remasking` (NeurIPS 2026, `arXiv:2606.12232`).
