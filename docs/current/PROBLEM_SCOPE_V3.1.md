# Beyond Premature Termination: Problem Scope, Symmetric Insights & Paper Blueprint (`V3.1 — P0 Audited`)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Status:** **P0 AUDITED & RECALIBRATED (`2026-12-02`)** | **Gate 4B Decision:** **SCENARIO A/B — CONDITIONAL GO TO `WS-5` FALSIFICATION**
> **Governing Docs:** [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md) *(22 audited papers)* | [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json) *(3-tier leak-free splits)* | [PHASE_A5_WS5_SPEC.md](PHASE_A5_WS5_SPEC.md) | [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md) | [CODEX_GPT61_REVIEW_V31.md](CODEX_GPT61_REVIEW_V31.md)

---

## TL;DR — The Whole Paper in 30 Seconds

1. **Decoding-Accessible Diversity:** Under default deterministic confidence/entropy samplers (`entropy`, `maskgit+`, `topk_margin`, `Semi-AR B=32`), post-trained discrete diffusion LLMs (`Dream-7B-Inst`, `LLaDA-8B-Inst`) exhibit sharp semantic homogenization relative to autoregressive (AR) reference curves (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`). Changing only the sampler (`alg_temp=1.0`, `origin`) recovers substantial diversity on the tested checkpoints and prompts without updating model weights (contrasting boundedly with OLMo 3 AR post-training loss in `arXiv:2604.16027`).
2. **The Real Problem (*Empirical Failure Transmutation*):** Simple inference interventions rotate errors across a three-way trade-off on tested configs rather than resolving all constraints simultaneously: **short/unfulfilled stubs & premature cutoffs (`H1`)** ↔ **forced-length canvas saturation & 4-gram loops (`(ON, ON)`)** ↔ **persistent semantic compression (`Semi-AR B=32`) or parallel quality degradation (`Explicit LTR` at `T=L/2`)**.
3. **Rigorous Next Step (`WS-5 -> Conditional Phase B`):** Symmetric AR/dLLM re-evaluation reveals that text-only `SymValidPair` is easily inflated by short unfulfilled stubs in non-`eos35` baselines (`EGI (OFF)` `0.261` despite `47.5%` outputs `<12` words). Before designing any new Phase B method, [PHASE_A5_WS5_SPEC.md](PHASE_A5_WS5_SPEC.md) runs a pre-registered `2×2` factorial test of **`EOSER × TAPS` (NeurIPS 2026)** on **truly untouched validation prompts (`val_unseen`, `40q`)** plus a verifiable **Short-Answer Constraint Suite (`20–30q`)** and **`BF16` `WS-3` replication**.

---

## 1. The Problem: Symmetric Evaluation & Empirical Failure Patterns

Evaluating $K=8$ generations symmetrically across dLLMs (`Dream-7B`, `LLaDA-8B`) and AR reference models (`Qwen2.5-7B`, `Llama-3.1-8B`) under `configs/r6_protocol.yaml` (`seed=42`, `BAAI/bge-m3`, `Mistral-7B-v0.3`) exposes why naïve interventions stall inside a three-way trade-off:

```mermaid
flowchart TD
    S["Post-Trained dLLM Checkpoint (Decoder-Accessible Diversity Preserved)"] --> D["Default Deterministic Samplers (entropy, maskgit+, TPP)"]
    D --> C1["Corner 1: Short Outputs, Refusals, and Unfulfilled Stubs (Short<12w 47%-91%)"]
    C1 -- "Fix A: Fixed EOS Block (eos35) / Time Suppression" --> C2["Corner 2: Forced-Length Saturation and 4-gram Loops (ActLen ~126, Rep4 5%-23%)"]
    C1 -- "Fix B: Semi-AR B=32 / Dynamic DAEDAL / LTR" --> C3["Corner 3: Persistent Compression H2 (Semi-AR SymVP 0.070 vs 0.160) or T=L/2 Breakdown"]
    C2 -. "Still loops on short prompts & lowers SymValidPair (0.081-0.119)" .-> GOAL["Target Zone: Complete Diverse Responses Across Short & Open Prompts (Rep4 < 2%, Compliance >= 85%, High SymValidPair)"]
    C3 -. "Compressed diversity / lower CovQA / T=L/2 loops" .-> GOAL
```

### Central Research Question (RQ)
> *Across `Dream-7B-Inst` (vs. `Qwen2.5-7B-Inst` reference) and `LLaDA-8B-Inst` (vs. `Llama-3.1-8B-Inst` reference) evaluated symmetrically, how much decoding-time homogenization stems from short/truncated validity loss (`H1`) vs. direct semantic compression (`H2`); why do existing baselines rotate among short-output/stubbing failure, forced-length repetition, and parallel `T=L/2` degradation; and does combining state-of-the-art 2026 baselines (`EOSER × TAPS`) resolve this trade-off on unseen validation prompts—or does a reproducible gap remain requiring state-dependent commitment control?*

---

## 2. Four Audited Empirical Insights (Symmetric `BF16 + FP32` Recompute)

### Insight 1 — Symmetric `H1` vs. `H2` Disentanglement (with `SymValidPair` Decomposition)
Fixing the `classify_open_outcome` asymmetry (`analyze_h1_h2_homogenization.py` previously passed `act_len` only on dLLM trajectories, unfairly marking valid `<16`-token AR titles/sentences `substantive` and identical dLLM outputs `truncated_stub`) and decomposing `SymValidPair = PairFrac × CondDissim` clarifies `H1` vs. `H2`:

| Regime & Split | Comparison | Exact Symmetric Finding (`p_holm`, prompt-level) | Calibrated Interpretation |
| :--- | :--- | :--- | :--- |
| **Default `entropy` (`pilot 30q`)** | `Dream-Inst` vs `Qwen T=1.0` | `SymValidPair 0.089 vs 0.143` (`p_holm=0.0108`), `PairFrac 0.613 vs 0.957` (`p_holm=0.0032`), while `CondDissim (n=20) = 0.150 vs 0.150` (`p_holm=1.0`) & `SymVS m=4 = 2.104 vs 2.192` (`p_holm=0.7800`) | Raw `entropy` collapse is **predominantly `H1` (`PairFrac` / short-stub loss)** *(note: `p_holm=1.0` reflects matched sample point estimates, not formal equivalence margin)*. |
| **`LLaDA Semi-AR B=32` (`pilot 30q`)** | `SymClean%=0.850` vs `Llama T=1.0` | Trails across ALL symmetric metrics: `SymValidPair 0.070 vs 0.160`, **`CondDissim 0.084 vs 0.156` (`n=27`)**, **`SymVS m=4 1.792 vs 2.230`**, **`CovQA 0.167 vs 0.338`** (all **`p_holm < 0.0001`**) | **Persistent `H2`** even when validity (`85%`) and length (`Words=57.9`) are largely intact. |
| **Matched Termination `(ON, OFF) -> (ON, ON)` (`fm4_30`)** | Equal `Words ~ 92–98`, `ShortAct<16 ~ 0%` | Adding `alg_temp=1.0` lifts `MaskGIT+ SymValidPair` (`0.036 -> 0.119`, `p_holm=0.0120` Dream; `0.039 -> 0.114`, `p_holm=0.0072` LLaDA) and `Prefix W=32` (`2.781 -> 4.557` Dream; `2.725 -> 4.223` LLaDA, `p_holm=0.0072`) | Removing deterministic order determinism directly raises semantic diversity when termination is matched. |
| **Length OLS & `2×2` Factorial (`WS-1`)** | `uncond_vs_05 ~ log1p(mean_words)` & $I_{AB}$ | OLS $R^2 = 0.048$ (Dream) / $0.005$ (LLaDA); $I_{AB}$ on `VS` is *complementary* and reduces `Rep4` (`-0.137, p=0.0128` Dream `maskgit+`; `-0.091, p=0.0248` LLaDA `maskgit+`) | Both termination control and order exploration help, yet fixed `(ON, ON)` leaves `4.6%–9.7%` repetition. |

---

### Insight 2 — Recomputed Baseline Scorecard Reveals Both Failure Transmutation AND a Stub-Validity Confound
Under **symmetric** evaluation (`results/phase_a5_plus/WS2_COMPLETE_ANALYSIS.md`), removing the `act_len < 16` penalty causes non-`eos35` methods (`EGI (OFF)`, `origin`, `Dream DAEDAL`, `Explicit LTR`) to jump sharply on raw `SymValidPair`—exposing an essential methodological lesson:

| Method & Budget (`fm4_30`: `10 CovQA + 10 InfChat`, `Dream / LLaDA`) | `InfNFE` *(frontier)* | `SymClean%` | `PairFrac` | `CondDissim` | **`SymValidPair`** | `Short<12w` | `Rep4%` | `ActLen` | `CovQA NormRec` | `Macro GeoPPL` | Honest Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`entropy (OFF, OFF)` (`T=L`)** | `128 / 128` | `67.5% / 71.3%` | `0.654 / 0.700` | `0.198 / 0.163` | `0.122 / 0.114` | **`80.0% / 67.5%`** | `0.0% / 0.2%` | `19.7 / 35.8` | `0.212 / 0.237` | — | Heavy short-output & refusal loss |
| **`tpp (OFF, OFF)` (`T=L`)** | `96 / 96` | `70.0% / 71.3%` | `0.700 / 0.700` | `0.202 / 0.160` | `0.141 / 0.112` | **`87.5% / 68.8%`** | `0.0% / 0.2%` | `18.7 / 34.5` | `0.212 / 0.250` | `16.62 / 21.02` | `30%` spurious refusals + short stubs |
| **`tpp + eos35` (`T=L`)** | `96 / 96` | `56.2% / 63.7%` | `0.450 / 0.604` | `0.181 / 0.145` | `0.066 / 0.079` | `3.7% / 0.0%` | **`20.6% / 10.2%`** | `127.3 / 126.1` | `0.237 / 0.237` | `3.36 / 3.72` *(loop)* | **Transmutes into severe loops** |
| **`egi (OFF, OFF)` (`T=L`)** | `96 / 96` | `91.2% / 83.8%` | `0.843 / 0.789` | `0.316 / 0.193` | **`0.261 / 0.155`** | **`47.5% / 27.5%`** | `0.2% / 0.3%` | `29.4 / 51.3` | `0.263 / 0.250` | `18.02 / 11.40` | **High text-only `SymVP` inflated by unfulfilled stubs!** |
| **`egi + eos35` (`T=L`)** | `96 / 96` | `62.5% / 63.7%` | `0.446 / 0.525` | `0.234 / 0.177` | `0.080 / 0.077` | `0.0% / 0.0%` | **`9.7% / 9.4%`** | `126.5 / 125.9` | `0.250 / 0.263` | `4.00 / 3.82` *(loop)* | **Transmutes into loops + saturation** |
| **`daedal` (ICLR'26 port, dynamic NFE)** | `56.5 / 39.6` | `96.3% / 76.2%` | `0.929 / 0.725` | `0.180 / 0.151` | **`0.160 / 0.099`** | **`31.2% / 40.0%`** | `0.3% / 0.3%` | `79.5 / 65.0` | **`0.212 / 0.212`** | `8.53 / 18.18` | Cheap NFE; weak on LLaDA & `CovQA` |
| **`Fixed maskgit+ (ON, ON)` (`T=L`)** | `128 / 128` | `71.3% / 78.7%` | `0.571 / 0.682` | `0.252 / 0.215` | `0.119 / 0.114` | `1.3% / 1.3%` | **`9.6% / 4.6%`** | `125.9 / 125.7` | `0.263 / 0.375` | `5.00 / 5.31` | High `CovQA`; saturates & loops |
| **`explicit_ltr` (`T=L`)** | `128 / 96` | `95.0% / 85.0%` | `0.904 / 0.811` | `0.258 / 0.199` | **`0.226 / 0.150`** | `11.3% / 20.0%` | `0.8% / 3.7%` | `88.0 / 81.9` | `0.263 / 0.250` | `5.93 / 6.65` | Strong sequential baseline at `T=L` |
| **`explicit_ltr` (`T=L/2`, Parallel)** | `48 / 48` | `76.2% / 77.5%` | `0.586 / 0.643` | `0.296 / 0.235` | `0.171 / 0.137` | `13.8% / 16.3%` | **`12.8% / 5.1%`** | `81.6 / 80.4` | `0.263 / 0.225` | **`21.87 / 21.29`** | **Breaks on Dream (`16x` Rep4, high PPL)** |
| **`(ON, ON)` (`T=L/2`, Parallel)** | `48 / 48` | `71.3% / 70.0%` | `0.589 / 0.593` | `0.209 / 0.175` | `0.108 / 0.081` | `2.5% / 0.0%` | **`9.2% / 7.3%`** | `124.5 / 126.7` | **`0.325 / 0.325`** | `5.38 / 5.18` | High `CovQA`, saturates & loops |
| **`AR T=1.0` (`Qwen / Llama` Ref.)** | — | `100% / 100%` | `1.000 / 1.000` | `0.205 / 0.210` | **`0.205 / 0.210`** | `10.0% / 17.5%` | `0.1% / 0.1%` | — | `0.263 / 0.475` | — | AR reference (notes: 128-tok cap clips prose) |

**Crucial Audit Discovery:** Inspection of `ws2_dream_egi_off` shows why raw text-only `SymClean%` (`words >= 3 && not refusal && rep4 < 0.05`) gives `0.261`: `EGI (OFF)` emits many **unfulfilled preambles and 4-word stubs** (e.g., cover letter -> `"Your cover letter is ready. Copy and paste here."`, movie plot -> `"Sure, here's the plot..."`, story -> `"The world was silent."`). Neither asymmetric `act_len < 16` (which mislabels genuine short answers like `infchat_032, 035` in AR vs dLLM) nor length-blind text heuristics suffice on their own—motivating prompt-aware compliance + early human completeness calibration in `WS-5`.

---

### Insight 3 — Mechanistic Probes (Exact Provenance & Honest Limits)
1. **Local Counterfactual `<eos>` Spillover (`WS-3` — `NF4` `Tesla T4` Pilot Probe):**
   - On `5` InfChat prompts (`Dream-7B-Inst`, `precision="nf4"`, candidate EOS states found across seeds `42–44` where top non-EOS tokens were punctuation `"`, `.`, `!`), committing `<eos>` vs top non-EOS token at the exact same early state $x_t$ and position $i^*$ spikes prefix $P_{\text{EOS}}$ (`1–4` ahead: `+0.6678`, `5–16`: `+0.2522`, `17–64`: `+0.2562`, `>64`: `+0.0152`), shifting `K=4` open-ended short-stop rates on `infchat_001, 017, 031` from `0.75–1.00 -> 0.00` (with two shifting to `ActLen = 127–128`).
   - **Planned P1 upgrade ([PHASE_A5_WS5_SPEC.md](PHASE_A5_WS5_SPEC.md)):** Replicate in **`BF16` across BOTH `Dream-7B-Inst` and `LLaDA-8B-Inst`**, pre-registered state selection, substantive non-EOS content controls, bidirectional distances, prompt-level CIs, and completion correctness checks.
2. **Noise-Timing Schedule Asymmetry (`WS-2d`, `entropy + eos35`, mean `alg_temp = 0.5`):**
   - Consistent with the temporal division of labor shown by *TAPS* (NeurIPS 2026, `arXiv:2601.22629`), **`high_to_low` (`1.0 -> 0.0`, $\widetilde{H}_\pi = 0.660 / 0.685$)** outperforms time-reversed **`low_to_high` (`0.0 -> 1.0`, $\widetilde{H}_\pi = 0.610 / 0.605$)** (`VS: 4.114 vs 3.790` / `3.880 vs 3.448`, `Rep4: 10.0% vs 14.8%` / `5.5% vs 9.5%`), while `first_step` ($\widetilde{H}_\pi = 0.007$) fails (`21.3%` Dream repeat).
   - **Honest comparison with `const05`:** Under `const05` (constant `0.5`, $\widetilde{H}_\pi = 0.692 / 0.712$), Dream `const05` achieves **`SymValidPair = 0.100, Rep4 = 7.5%`** vs `high_to_low` `0.081, 10.0%` (differences not statistically significant on `n=10`), and LLaDA `const05` achieves `0.098, 8.1%` vs `0.100, 5.5%`. Thus `const05` remains a mandatory baseline alongside `high_to_low` and `TAPS`, and annealing alone does not prevent `5.5%–10.0%` loops under `eos35`.

---

### Insight 4 — Explicit Negative Controls
| Retracted / Negative Claim | Verified Evidence | Paper Treatment |
| :--- | :--- | :--- |
| **`FM-3` PopQA Tail Collapse under step compression** | `PopQA Full 200q` (`BF16`, `T=64->16`): `R-THR = 0.990 [0.837, 1.124]` (`p=0.874` Dream); `1.092 [0.930, 1.298]` (`p=0.746` LLaDA) | **Dropped** from core claims; concise negative control |
| **Absolute `AR-init vs From-scratch` dichotomy** | Both `Dream` & `LLaDA` exhibit Failure Transmutation; legacy Dream `AR-lock` came from `fp16 NaN` (`A3=A0`, `A2=A1`) | **Retracted**; forensic `fp16 NaN` lesson reported |
| **dLLM post-training resistance on `CovQA`** | Paired `Base -> Inst` DiD vs AR twins: `p_holm = 0.3312–1.0000` | **Retracted** |
| **Hard PPL target & sweeping "weights lost vs intact"** | Loop-heavy runs deflate `GeoPPL` (`3.11–3.76`); AR `2604.16027` only tested OLMo 3; `non-fm4_30` had prior `pilot 30q`/`PopQA` exposure | **`Prompt-Macro GeoPPL`** diagnostic only; strict 3-tier [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json) |

---

## 3. Pre-Phase B Falsification (`WS-5`) & Unified Gate B Criteria

### 3.1. Stage Gate Before Phase B (`WS-5`: `2×2 EOSER × TAPS`)
Phase B controller development (`Step B1–B3`) is **explicitly conditional on Decision State 4** in [PHASE_A5_WS5_SPEC.md](PHASE_A5_WS5_SPEC.md):
- Run a faithful `2×2` factorial port of **`EOSER`** (`c_i <- gamma_s * c_i` ranking) and **`TAPS`** (NeurIPS 2026 prompt-span perturbation + norm projection) on shared base sampler `entropy` at `T=L` and `T=L/2`, validate on **`val_unseen` (`40q`) + `20–30` Verifiable Short-Answer Constraint Suite**, and replicate `WS-3` in `BF16` across both Dream and LLaDA.
- Only if `EOSER × TAPS` and `const05` / `Explicit LTR` reproducibly leave an unresolved gap on `val_unseen` do we proceed to a **state-dependent iso-NFE controller** (which must prove state-sensitivity at fixed decoding step $t$ and predict quality on unseen prompts). Otherwise (Decision State 3), we deliver a clean ACL 2027 **Diagnosis + Symmetric Recovery Conditions** paper without forcing an unnecessary algorithm.

### 3.2. Unified Gate B Criteria (1 Primary Outcome + Mandatory Non-Skippable Constraints)
Evaluated symmetrically on **both `Dream-7B-Inst` and `LLaDA-8B-Inst`** at both `T = L` and parallel `T = L/2` (prompt-level bootstrap CIs on `val_unseen` + Short-Answer Suite; explicit cost–quality frontier reporting):
1. **Primary Outcome (`SymValidPair`):** Maximize joint **`SymValidPair = PairFrac × CondDissim`** (strictly beating `(ON, ON)`, `const05`, `DAEDAL`, and `Parallel Explicit LTR`, and matching/exceeding AR reference within a pre-specified margin), with `ValidVS m=4` reported alongside decomposed `PairFrac` and `CondDissim`.
2. **Mandatory Non-Skippable Quality & Completeness Constraints (ALL must pass; no `4/5` rule):**
   - `4-gram Repeat < 0.02` (hard fail if `>= 0.05`) and `SpuriousRefusal <= 0.05`,
   - **`SymClean% >= 0.85`** and `Distinct-2 >= 0.60`,
   - **Non-Stubbing & Constraint Compliance:** Short-Answer Constraint Compliance **`>= 0.85`**, elaborative-prompt `Short<12w` bounded near AR reference (preventing `EGI`-style unfulfilled stubs), early `PunctCutoff` (`words < 60`) checked on non-capped prose, plus early human completeness audit,
   - **`CovQA NormRecall@8 >= 0.27`** (`Dream`) and **`>= 0.32`** (`LLaDA`), with per-response `CovQA` correctness verified beyond substring alias matching.
3. **Diagnostic Guardrails:** Report **`Prompt-Macro GeoPPL`**, **`BGE-M3 Prompt–Response Alignment`** (synthetic-drift calibrated), `Mean NFE`, wall-clock latency, and canvas length.

---

## 4. Positioning Across 22 Verified 2025–Dec 2026 Papers (ACL 2027 Special Theme)

*(Full citation table, corrected arXiv IDs, and claim audit in [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md).)*

| Literature Cluster | Audited 2025–2026 Works | What They Address | Distinct Contribution of Our ACL 2027 Paper |
| :--- | :--- | :--- | :--- |
| **1. `<eos>` Overflow & Length Control** | *Rainbow Padding* (ICLR'26, `2510.03680`), *VoidPadding* (`2606.17999`), *EOSER* (`2509.23924`), *DAEDAL* (ICLR'26), *LR-DLLM* (`2602.07546`), *Survival-Guided* (EMNLP'26, `2608.26374`) | Training-time padding (*Rainbow/Void*), step-decayed `EOSER`, or `pass@1`/speed length control. | Evaluates dynamic/EOS control under **symmetric $K=8$ homogenization & `CovQA`**; reveals `DAEDAL` cost–quality trade-off (`56.5/39.6` NFE, `CovQA=0.212`, LLaDA `SymVP=0.099`) and tests `EOSER` under strict `2×2` controls. |
| **2. Diversity-Oriented dLLM Samplers** | *TAPS* (NeurIPS'26, `2601.22629`), *Locally Confident* (COLM'26, `2604.00375`), *SAKE* (ICML'26, `2608.00024`), *Self-Repulsive `SR`* (`2609.39560`) | Conditioning annealing (*TAPS*), `IMH` (`pass@k`), kernel Rényi guidance (*SAKE*), batch-coupled repulsion (*SR*). | Focuses on **i.i.d. single-sample decoding** under strict length/completeness constraints; empirically tests `TAPS` × `EOSER` and shows annealing (`const05` / `high_to_low`) alone still loops under fixed `eos35`. |
| **3. Sampler Bias & Parallel Reliability** | *Flexibility Trap* (ICML'26, `2601.15165`), *Sampler Correctness* (ICML'26, `2602.19619`), *LCR/TPP/EGI* (`2609.34509`), *Fork-dLLM* (`2609.39859`), *RPD* (`2609.36452`), *Who Gets Unmasked?* (`2610.24795`) | LCR filtering bias, peeking/fork order, layerwise stability (*RPD*), stereotype fairness (*FFS*). | Uncovers the **stub-validity confound in `EGI (OFF)`**, documents **`T=L/2` `Explicit LTR` degradation** (`Dream Rep4=12.8%`), and complements counterfactual `<eos>` spillover (`WS-3`). |
| **4. Post-Hoc Confidence Remasking** | *ReMDM* (`2503.00307`), *Re-evaluating Confidence Remasking* (NeurIPS'26, `2606.12232`) | Iterative remasking loops; `2606.12232` finds remasking can worsen stochastic diversity collapse. | Targets **initial forward commitment** at controlled NFE without post-hoc remasking loops. |
| **5. LLM Homogenization (ACL'27 Theme)** | Sourati (`2508.01491`), Wright (`2510.04226`), Rios-Sialer (`2601.06116`), *Post-Training Diversity Collapse* (`2604.16027`) | Epistemic collapse & OLMo 3 post-training loss in **AR LLMs**. | Provides **symmetric `dLLM` + AR reference diagnosis** (`H1` vs `H2`, `CovQA`, set-level human audit), quantifying how much diversity remains decoder-accessible on `Dream-7B` & `LLaDA-8B` vs OLMo 3 AR findings. |

### Four Core Paper Contributions & Split Governance (`SPLIT_MANIFEST.json`)
- **C1 — Symmetric `H1` vs `H2` Homogenization Audit:** Eliminates AR/dLLM trajectory validity bias, decomposes `SymValidPair = PairFrac × CondDissim`, exposes the unfulfilled-stub confound in naive text filters, and proves persistent `H2` compression in `Semi-AR B=32` (`p_holm < 0.0001`).
- **C2 — Empirical Failure Pattern & Cost–Quality Frontier (`T=L` and `T=L/2`):** Benchmarks `TPP`, `EGI`, `DAEDAL`, `Fixed (ON, ON)`, `Explicit LTR`, and `2×2` `EOSER × TAPS` across symmetric diversity, short-answer compliance, repetition, and NFE cost.
- **C3 — Counterfactual `<eos>` Spillover & Timing Controls:** `WS-3` (`NF4` pilot + planned `BF16` Dream/LLaDA replication) alongside `const05` vs `high_to_low` / `low_to_high` / `first_step`.
- **C4 — Verified `test_unseen` Confirmation & Set-Level Human Audit:** Strictly separates `dev_touched` (`30 CovQA + 30 InfChat + 200 PopQA`), `val_unseen` (`40q`), and **`test_unseen` (`145q`: `95 CovQA + 50 InfChat`)** for Phase C final confirmation alongside dual-annotator human completeness and set-level idea diversity auditing.
