# Beyond Premature Termination: Problem Scope, Insights & Paper Blueprint (`V3.1`)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Status:** **FROZEN & SIGNED OFF — GATE 4B CLOSED (`2026-12-02`)** | **Verdict:** **SCENARIO A/B — STRONG CONDITIONAL GO**
> **Evidence & Execution Docs:** [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md) | [PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md) | [PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md) *(superseded)*

---

## TL;DR — The Whole Paper in 30 Seconds

1. **The Apparent Paradox:** Under default deterministic samplers (`entropy`, `maskgit+`, `topk_margin`, `Semi-AR B=32`), post-trained discrete diffusion LLMs (`Dream-7B`, `LLaDA-8B`) **homogenize *worse* than their autoregressive (AR) twins** (`Qwen2.5-7B`, `Llama-3.1-8B`)—yet position-stochastic decoding (`origin` / `alg_temp=1.0`) proves their weights still retain **higher** latent diversity than AR `T=1.0`.
2. **The Real Problem (*Failure Transmutation*):** Existing inference fixes do not cure this collapse; they **trade one failure mode for another** across a 3-corner triangle—**Premature Truncation (`H1`)** ↔ **Forced-Length Saturation & 4-gram Repetition** ↔ **Valid Diversity Compression (`H2`) / Parallel Breakdown (`T=L/2`)**.
3. **Why It Happens & What We Build:** Three-branch causal interventions show a single early `<eos>` commitment spikes prefix `<eos>` probability by **`+66.8 pp`** (`1–4` tokens ahead), while matched-mean temperature scheduling proves early *multi-step* position exploration (`high_to_low`) strictly beats `low_to_high` and single-step noise (`first_step`). We turn these insights into a **training-free, strict iso-NFE (`forwards == T`) commitment controller** effective at both `T=L` and parallel `T=L/2`.

---

## 1. The Problem: Why Do Discrete Diffusion LLMs Collapse at Inference Time?

Under $K=8$ sampling with frozen protocol (`seed=42`, `BF16 + FP32`, `BAAI/bge-m3`, `Mistral-7B-v0.3`), post-trained dLLMs look trapped inside **The Failure Transmutation Triangle**:

```mermaid
flowchart TD
    S["Post-Trained dLLM Weights (Rich Latent Diversity Preserved)"] --> D["Default Deterministic Decoding (entropy, maskgit+, TPP)"]
    D --> C1["Corner 1: Premature Termination H1 (Trunc 69%-95%, ActLen 13-36, ValidPair 0.005-0.045)"]
    C1 -- "Fix A: Suppress EOS (eos35) / Length Padding" --> C2["Corner 2: Forced-Length Saturation and Loops (ActLen ~126, Rep4 9%-23%)"]
    C1 -- "Fix B: Semi-AR B=32 / EGI / DAEDAL / LTR" --> C3["Corner 3: Persistent H2 or T=L/2 Breakdown (ValidPair 0.033-0.097, Rep4 12.8% at T=L/2)"]
    C2 -. "Still misses valid diversity gap" .-> GOAL["Target Zone: Valid Semantic Diversity Recovery (ValidPair >= 0.15, Rep4 < 2%, Trunc < 5% at Iso-NFE)"]
    C3 -. "All 2026 baselines fail to reach" .-> GOAL
```

### Central Research Question (RQ)
> *Across matched twin dLLM–AR controls (`Dream-7B/Qwen2.5-7B` and `LLaDA-8B/Llama-3.1-8B`), how much of inference-time homogenization comes from premature truncation (`H1`) vs. direct sampler-induced diversity compression (`H2`); why do existing 2026 length-control and arbitrary-order baselines fail to break **Failure Transmutation**; and can a **training-free, strict iso-NFE commitment controller** recover valid semantic diversity and multi-answer coverage at both full-step (`T=L`) and parallel (`T=L/2`) budgets?*

---

## 2. Four Verified Empirical Insights (`BF16 + FP32` Evidence)

### Insight 1 — Collapse Combines Truncation (`H1`) and Direct Compression (`H2`), and Is Purely Inference-Time
* **Plain takeaway:** Raw `entropy (OFF, OFF)` homogenization is driven mainly by heavy truncation (`H1`). However, once length/termination is matched or preserved, a genuine diversity gap (`H2`) remains—while unlocking position stochasticity proves post-trained dLLM weights have *not* lost diversity.

| Evidence Regime | What Is Compared | Key Verified Finding (`p_holm`) | Interpretation |
| :--- | :--- | :--- | :--- |
| **Default `entropy` (`pilot 30q`)** | Valid common prompts (`m=4`, `n=6` Dream / `n=8` LLaDA; `Clean%=19.2% / 29.6%`) | `ValidVS m=4` matches AR (`2.208 vs 2.221` Qwen `T=1.0`, `1.754 vs 1.767` Llama `T=0.6`, `p_holm=1.0`) | Raw `entropy` collapse is largely **`H1` (truncation)** |
| **`LLaDA Semi-AR B=32` (`pilot 30q`)** | `Clean%=65.0%` (`n=21` common at `m=4`) vs `Llama T=1.0` | Trails on `ValidVS m=4` (`1.771 vs 2.080`), `ValidPair` (`0.041 vs 0.160`), `CovQA` (`0.167 vs 0.338`, all **`p_holm < 0.0001`**) | Persistent **`H2` (direct compression)** |
| **Matched Termination `(ON, OFF) -> (ON, ON)` (`fm4_30`)** | Equal `Words ~ 92–98`, `Trunc ~ 0%` on `MaskGIT+` | Position noise lifts `ValidPair Clean` (`0.036 -> 0.119`, `p_holm=0.012` Dream; `0.039 -> 0.114`, `p_holm=0.0072` LLaDA) | Position determinism directly causes **`H2`** |
| **Length OLS & `2×2` Factorial (`WS-1`)** | `uncond_vs_05 ~ log1p(mean_words)` & `I_AB` on `mean_rep4` | Length explains almost zero variance (`R² = 0.048` Dream, `0.005` LLaDA); `I_AB` on `VS` is *complementary* and cuts `Rep4` (`-0.137, p=0.0128` Dream `maskgit+`; `-0.091, p=0.0248` LLaDA `maskgit+`) | Both axes are needed, yet naive `(ON, ON)` still leaves residual `Rep4` |

*(Methodological caveat: post-treatment conditioning on observed validity/length is reported strictly alongside experimental `(ON, OFF)` vs `(ON, ON)` contrasts.)*

---

### Insight 2 — Every Existing 2026 Baseline Remains Trapped in Failure Transmutation
* **Plain takeaway:** No 2026 baseline—whether select-then-sample (`TPP`), entropy-guided initialization (`EGI`), dynamic length expansion (`DAEDAL`, ICLR'26), `Semi-AR B=32`, fixed `(ON, ON)`, or `Explicit LTR`—simultaneously prevents truncation, eliminates repetition, and approaches the `AR T=1.0` valid-diversity ceiling (`ValidPair = 0.205–0.210`). Crucially, sequential `Explicit LTR` looks strong at `T=L` **only to break sharply in parallel `T=L/2`**.

| Method & Budget (`fm4_30`, `Dream / LLaDA`) | `Mean NFE` *(Cov+Inf)* | `TruncRate` | `Rep4%` | `ActLen` | `Clean%` | `ValidPair (Clean)` | `CovQA NormRec` | `Macro GeoPPL` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`entropy (OFF, OFF)` (`T=L`)** | `96.0 / 96.0` | `80.0% / 67.5%` | `0.0% / 0.2%` | `19.7 / 35.8` | `20.0% / 32.5%` | `0.045 / 0.018` | `0.212 / 0.237` | `17.42 / 20.38` | **Truncates (`H1`)** |
| **`tpp (OFF, OFF)` (`T=L`)** | `96.0 / 96.0` | **`87.5% / 68.8%`** | `0.0% / 0.2%` | `18.7 / 34.5` | `12.5% / 31.2%` | `0.014 / 0.026` | `0.212 / 0.250` | `16.62 / 21.02` | **Still Truncates** |
| **`tpp + eos35` (`T=L`)** | `96.0 / 96.0` | `0.0% / 0.0%` | **`20.6% / 10.2%`** | `127.3 / 126.1` | `56.2% / 63.7%` | `0.066 / 0.079` | `0.237 / 0.237` | `3.36 / 3.72` *(loop)* | **Transmutes -> Loops** |
| **`egi (OFF, OFF)` (`T=L`)** | `96.0 / 96.0` | **`45.0% / 27.5%`** | `0.2% / 0.3%` | `29.4 / 51.3` | `52.5% / 65.0%` | `0.084 / 0.071` | `0.263 / 0.250` | `18.02 / 11.40` | **Truncates (~1/3–1/2)** |
| **`egi + eos35` (`T=L`)** | `96.0 / 96.0` | `0.0% / 0.0%` | **`9.7% / 9.4%`** | `126.5 / 125.9` | `62.5% / 63.7%` | `0.080 / 0.077` | `0.250 / 0.263` | `4.00 / 3.82` *(loop)* | **Transmutes -> Loops** |
| **`daedal` (ICLR'26 port, dynamic)** | `56.5 / 39.6` | **`31.2% / 40.0%`** | `0.3% / 0.3%` | `79.5 / 65.0` | `68.8% / 58.8%` | **`0.090 / 0.039`** | **`0.212 / 0.212`** | `8.53 / 18.18` | **Truncates + Low Diversity** |
| **`Fixed maskgit+ (ON, ON)` (`T=L`)** | `96.0 / 96.0` | `0.0% / 0.0%` | **`9.6% / 4.6%`** | **`125.9 / 125.7`** | `71.3% / 78.7%` | `0.119 / 0.114` | `0.263 / 0.375` | `5.00 / 5.31` | **Saturates + Repeat Gap** |
| **`explicit_ltr` (`T=L`)** | `96.0 / 96.0` | `10.0% / 18.8%` | `0.8% / 3.7%` | `88.0 / 81.9` | `85.0% / 76.2%` | `0.155 / 0.104` | `0.263 / 0.250` | `5.93 / 6.65` | **Strong only at `T=L`** |
| **`explicit_ltr` (`T=L/2`, Parallel)** | `48.0 / 48.0` | **`15.0% / 15.0%`** | **`12.8% / 5.1%`** | `81.6 / 80.4` | `61.3% / 67.5%` | `0.096 / 0.097` | `0.263 / 0.225` | **`21.87 / 21.29`** | **Breaks at `T=L/2` (`16x` Rep4 Dream)** |
| **`(ON, ON)` (`T=L/2`, Parallel)** | `48.0 / 48.0` | **`2.5% / 0.0%`** | `9.2% / 7.3%` | `124.5 / 126.7` | `70.0% / 70.0%` | `0.107 / 0.081` | **`0.325 / 0.325`** | `5.38 / 5.18` | **Beats LTR at `T=L/2`, still loops** |
| **`AR T=1.0` (`Qwen / Llama` Ref.)** | — | — | `0.1% / 0.1%` | — | `100% / 100%` | **`0.205 / 0.210`** | `0.263 / 0.475` | — | **Valid-Diversity Ceiling** |

---

### Insight 3 — Two Mechanistic Root Causes Explain *Why* This Happens
1. **Asymmetric Backward EOS Spillover (`WS-3`, 3-branch same-position intervention on `Dream-Inst`, `T4`):**
   - Holding early decoding state $x_t$ ($t \le 7$) and exact position $i^*$ fixed, comparing **Branch A (`commit <eos>`)** vs. **Branch B (`keep [MASK]`)** and **Branch C (`commit top non-EOS content`)**:
   - Committing `<eos>` instead of content (`A - C`) spikes prefix $P_{\text{EOS}}$ by **`+0.6678`** (`1–4` tokens ahead), **`+0.2522`** (`5–16` ahead), and **`+0.2562`** (`17–64` ahead)—while distant prefix (`>64`) barely moves (`+0.0152`).
   - Downstream (`K=4` matched-NFE rollouts): flipping just that single early `<eos>` decision drops open-ended truncation from **`0.75–1.00 -> 0.00`** (`infchat_001, 017, 031`) while short prompts (`infchat_032, 035`) still finish naturally at `ActLen = 15.0`.
2. **Multi-Step Early Exploration Asymmetry (`WS-2d`, `entropy + eos35` at matched mean `alg_temp = 0.5` with $\widetilde{H}_\pi$):**
   - **`first_step`** (stochasticity only on step 1, $\widetilde{H}_\pi = 0.007$) fails (`Dream Rep4 = 21.3%`, `ValidPair = 0.065`, $p_{\text{holm}}=0.0372$ vs `const05`).
   - **`high_to_low` (`1.0 -> 0.0`, $\widetilde{H}_\pi = 0.660 / 0.685$)** strictly outperforms time-reversed **`low_to_high` (`0.0 -> 1.0`, $\widetilde{H}_\pi = 0.610 / 0.605$)** on both dLLMs (`VS: 4.114 vs 3.790` Dream, `3.880 vs 3.448` LLaDA; `Rep4: 10.0% vs 14.8%` Dream, `5.5% vs 9.5%` LLaDA; `ValidPair: 0.081 vs 0.068` Dream, `0.100 vs 0.087` LLaDA, with LLaDA `ValidVS m=4 = 2.404`).

---

### Insight 4 — Honest Negative Controls (What We Explicitly Ruled Out)

| Retracted / Negative Hypothesis | Verified BF16 + FP32 Evidence | Paper Treatment |
| :--- | :--- | :--- |
| **`FM-3` PopQA Tail Collapse under step compression** | `PopQA Full 200q` (`T=64->16`): `R-THR = 0.990 [0.837, 1.124]` (`p=0.874` Dream); `1.092 [0.930, 1.298]` (`p=0.746` LLaDA) | **Dropped** from core claims; reported briefly as clean negative control |
| **`AR-init vs From-scratch` architectural dichotomy** | `Dream` and `LLaDA` suffer the same Failure Transmutation family; legacy Dream `AR-lock` came from `fp16 NaN` (`A3 = A0`, `A2 = A1`) | **Retracted**; forensic `fp16 NaN` lesson reported concisely |
| **dLLM post-training resistance on `CovQA`** | Paired `Base -> Inst` DiD vs AR twins: `p_holm = 0.3312–1.0000` | **Retracted**; no overclaiming on `CovQA` resistance |
| **Hard PPL target & universal NF4 invariance** | Loop-heavy runs deflate `GeoPPL` (`3.11–3.76`); NF4 pilot check `|ΔTrunc|=0.012` on `fm4_30` only | **`Prompt-Macro GeoPPL`** used strictly as guardrail; no universal quantization extrapolation |

---

## 3. Phase B Method Direction & Locked Acceptance Criteria

### 3.1. Method Direction (Candidate Mechanism, Data-Driven, Strict Iso-NFE)
To break out of all three corners of the Failure Transmutation Triangle **without training or extra forward passes (`forwards == T`)**, Phase B pairs two mechanisms directly motivated by `WS-3` and `WS-2d`:

```mermaid
flowchart LR
    X["State x_t at Step t (Budget T = L or L/2)"] --> G["1. State-Dependent Termination Gate (Asymmetric EOS vs Content Utility)"]
    G --> E["2. Multi-Step Early Exploration Schedule (High to Low + Refinement)"]
    E --> C["Commit k_t Tokens at Strictly Iso-NFE (forwards == T)"]
    C --> OUT["Short Prompts Stop Cleanly + Open Prompts Stay Diverse Without Loops"]
```

1. **State-Dependent Termination Gating (Not Fixed `eos35`):** Prevent premature backward `<eos>` cascades early only while content commitment risk remains unresolved, releasing `<eos>` naturally once prefix completion is warranted—eliminating both `Trunc = 70%–95%` and forced `ActLen = 126` saturation on short prompts (`infchat_032, 035`).
2. **Early Multi-Step Position Exploration (`High -> Low`):** Spread structural exploration across early steps (avoiding `first_step` brittleness) and anneal smoothly into confident late refinement—preserving parallel `T=L/2` diversity without `Explicit LTR` degradation or repetition loops.

### 3.2. Five Locked Gate B Exit Criteria (At BOTH `T = L` and Parallel `T = L/2`)
Evaluated on **both `Dream-7B-Inst` and `LLaDA-8B-Inst`** at strict **iso-NFE (`forwards == T`)** against `Semi-AR B=32`, `TPP`, `EGI`, `DAEDAL`, `Fixed (ON, ON)`, and `Explicit LTR`:

| Criterion | Locked Target | Why It Matters |
| :--- | :--- | :--- |
| **1. Stop Premature Termination** | `TruncRate < 0.05`, `SpuriousRefusal <= 0.05` | Eliminates `H1` & false refusals |
| **2. Stop Saturation & Loops** | `4-gram Repeat < 0.02`, `CleanValid% >= 0.85`, break `ActLen=126` on short prompts | Proves we did not just transmute `H1` into padding loops |
| **3. Close Valid-Diversity Gap** | **`ValidPair (Clean) >= 0.15`**, common-support `ValidVS m=4 >= AR T=1.0` | Beats all 2026 baselines (`0.039–0.119`) toward AR ceiling (`0.205–0.210`) |
| **4. Multi-Answer Coverage** | **`CovQA NormRecall@8 >= 0.27`** (`Dream`), **`>= 0.32`** (`LLaDA`) | Preserves/beats factual breadth at both `T=L` and `T=L/2` |
| **5. Fluency Guardrail & Human Audit** | `Distinct-2 >= 0.60`, report `Prompt-Macro GeoPPL` (guardrail), Phase C Dual-Annotator Human Audit ($\alpha \ge 0.70$) | Prevents gaming; verifies real idea diversity (`Set-Level`) |

---

## 4. Positioning in Literature & ACL 2027 Paper Blueprint

### 4.1. Direct Comparison vs. 9 Verified 2025–2026 Papers

| Literature Cluster | Key 2025–2026 Works | What They Solve | How Our ACL 2027 Paper Differs |
| :--- | :--- | :--- | :--- |
| **EOS Overflow & Dynamic Length** | *Rainbow Padding* (ICLR'26), *DAEDAL* (ICLR'26), *Survival-Guided* (EMNLP'26), *LR-DLLM* (02/26) | Single-sample `pass@1` & speed; *Rainbow Padding* needs LoRA fine-tuning. | First **training-free $K=8$ Distributional Homogenization & `CovQA` diagnosis**; proves faithful `DAEDAL` still suffers `31%–40%` truncation, low `ValidPair` (`0.039–0.090`), and `CovQA = 0.212`. |
| **Sampler Bias & Arbitrary Order** | *Flexibility Trap* (ICML'26), *LCR Traps Flexibility* (09/26), *Who Gets Unmasked?* (10/26), *Sampler Correctness* (ICML'26) | Token-selection bias (LCR), peeking bias, stereotype / reasoning rollouts. | Shows `select-then-sample` (`entropy`, `TPP`) & `EGI` **still trigger Failure Transmutation**; isolates **`+66.8 pp` same-position EOS spillover** and **`T=L/2` `Explicit LTR` breakdown**. |
| **Post-Hoc Confidence Remasking** | *ReMDM* (2025), *Re-evaluating Confidence Remasking* (06/26) | Post-hoc remask repair loops (extra NFEs or stochastic diversity loss). | Controls **initial commitment at strict `iso-NFE` (`forwards == T`)** without extra remasking passes. |

### 4.2. Four Core Paper Contributions & Scope Governance
- **C1 — Controlled Twin Diagnosis (`H1` vs `H2`):** Disentangles truncation-driven collapse (`H1`) from persistent sampler compression (`H2`) across matched `Dream/Qwen2.5` and `LLaDA/Llama-3.1` twins (`ValidVS m=4`, `ValidPair Clean`, `CovQA NormRecall@8`).
- **C2 — Formalizing *Failure Transmutation* Across 2026 Baselines:** Shows across `TPP`, `EGI`, `DAEDAL`, `Semi-AR`, `Fixed (ON, ON)`, and `Parallel Explicit LTR (T=L/2)` why naive fixes rotate failures instead of recovering valid semantic diversity.
- **C3 — Mechanistic Root Causes:** Quantifies 3-branch same-position EOS spillover (`+66.8 pp` at `1–4` distance) and matched-mean noise-timing asymmetry (`high_to_low > low_to_high >> first_step`).
- **C4 — Iso-NFE Controller & Held-Out + Human Validation:** Delivers a training-free controller (`T=L` & `T=L/2`) confirmed on the **unseen held-out `non-fm4_30` split** of `445q` (`data/frozen/`) alongside a **Dual-Annotator Set-Level Human Audit** (explicitly keeping SFT/LoRA padding, multi-pass remasking `> T`, and `FM-3` tail-collapse claims out of scope).
