# Phase A.5 — Numerical Validity & Scientific Revalidation Spec (Reopened Scope)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Status:** **GATE 2A READOUT COMPLETE (2026-12-01 — Unified Scenario B Confirmed; FM-3 Dropped)** — All `35/35` native `BF16` runs on Modal `A100-40GB` have finished and been downloaded to [results/phase_a_bf16/all_runs/](../../results/phase_a_bf16/all_runs/). **Phase B (`PA-AMR`) and Full `445q` runs remain PAUSED until Stage 0 fixes + Stage 2 (`2×2` Factorial & Decoupled Canvas) pass Gate 4.**
> **Companion Documents:** [PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md) (Cards A5-0..A5-5 & Decision Rules) | [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md) (Stage 0–4 TDD Plan & Modal/T4 Runbooks) | [r6_protocol.yaml](../../configs/r6_protocol.yaml)
> **Frozen Seed:** `42` | **Frozen Datasets:** `data/frozen/` (`445` questions, untouched) | **Primary Execution:** Modal `A100-40GB` (`bfloat16` weights + `float32` sampler arithmetic) + local `Tesla T4` (`nf4` + `float32` sampler arithmetic for cheap checks)

---

## 1. Executive Summary: Why Phase A.5 Is Mandatory

An independent code & statistical audit combined with direct inspection of newly downloaded native **`bfloat16`** runs on Modal `A100-40GB` ([results/phase_a_bf16/](../../results/phase_a_bf16/)) established that **a numerical bug in upstream Dream-7B `fp16` entropy calculation** invalidated several central claims in [PHASE_A_FINAL_DIAGNOSTIC_REPORT.md](PHASE_A_FINAL_DIAGNOSTIC_REPORT.md), alongside secondary measurement, statistical, and reproducibility defects.

We strictly separate three layers:

1. **Research Problem — VALID (Unchanged):**
   *Diagnosing and mitigating inference-time homogenization and knowledge degradation in Discrete Diffusion Large Language Models (dLLMs).* The core research questions (how decoding order, greedy token commitment, and parallel step compression govern diversity, fluency, premature termination, and factual retrieval) remain scientifically sound.
2. **Research Insights — RESOLVED BY COMPLETE 35-RUN NATIVE `BF16` READOUT (UNIFIED SCENARIO B):**
   - **Formally Retracted / Dropped:**
     - *"Dream inherits AR-lock ($\rho_{\text{LTR}}=1.000, H_{\text{ord}}=0.000$) from Qwen"* & *"AR-initialized vs From-scratch architectural dichotomy"* — **Refuted**: in native `BF16`, `Dream-Inst entropy` is non-LTR (`rho_LTR=0.636`, `H_ord=0.64` on `InfChat`; `rho_LTR=0.173` on `PopQA`) and collapses **even harder** than `LLaDA-Inst`!
     - *"dLLMs are more resistant to post-training `CovQA` collapse than AR twins"* — **Refuted**: paired DiD tests on `BF16` `CovQA` (`n=30`) are non-significant (`Dream vs Qwen T=0.6`: `p=0.255`; `Qwen T=1.0`: `p=1.000`; `LLaDA vs Llama T=0.6`: `p=0.281`), and both dLLMs under deterministic `entropy` (`0.146–0.150`) trail tuned AR (`Qwen T=1.0 = 0.196`, `Llama T=1.0 = 0.338`).
     - **`FM-3` (*PopQA Asymmetric Long-Tail Collapse at $T=64\to 16$*):** **Formally Dropped from main claims** — on `PopQA Full (200q, K=8)` in native `BF16`, neither dLLM degrades: `Dream-Inst` (`dHead=-0.0088, p=0.643`; `dTail=-0.0037, p=0.874`; **`R-THR=0.990 [0.837, 1.124]`**) and `LLaDA-Inst` (`dHead=-0.0200, p=0.345`; `dTail=+0.0037, p=0.746`; **`R-THR=1.092 [0.930, 1.298]`**).
   - **Strongly Confirmed Universally Across BOTH `Dream-7B` AND `LLaDA-8B` in Native `BF16`:**
     - **Universal Post-Training × Greedy-Commitment Early EOS Flood:** Base models stay clean under `entropy` (`Dream-Base`: `ActLen=115.9, Trunc=0.033, Sub=0.925`; `LLaDA-Base`: `ActLen=125.7, Trunc=0.004, Sub=0.954`). After `Base -> Instruct`, **ALL** deterministic confidence/entropy samplers (`entropy`, `maskgit+`, `topk_margin`) catastrophically collapse on **BOTH** dLLMs: `Dream-Inst entropy` (`ActLen=12.8, Trunc=0.808, EarlyEOS=0.849, Sub=0.192`; `open_fewshot`: `ActLen=4.8, Trunc=0.954, Sub=0.046`) and `LLaDA-Inst entropy` (`ActLen=30.1, Trunc=0.696, EarlyEOS=0.738, Sub=0.304`; `open_fewshot`: `ActLen=10.7, Trunc=0.929, Sub=0.071`). Even `Semi-AR B=32` leaves heavy truncation on Dream (`Trunc=0.588, ActLen=24.8, Sub=0.412`) and compresses diversity on LLaDA (`D2=0.388–0.410`, `Trunc=0.267–0.400`).
     - **Universal Failure Transmutation (`Early EOS Flood -> Secondary 4-gram Repetition Trap`):** `Probe 1 (eos_suppress_frac=0.35)` cures truncation (`Trunc -> 0.000`) on both models, but explodes 4-gram repetition on **BOTH** (`Dream maskgit+ eos35`: `0.0% -> 23.0%`, `D2=0.349`; `LLaDA entropy eos35`: `0.2% -> 10.4%`, `D2=0.510`).
     - **Universal Orthogonal Position Stochasticity (`Probe 3: alg_temp=1.0`):** Now running cleanly on **BOTH** models in `BF16`, `alg_temp=1.0` unlocks `CovQA NormRecall@8` (`0.212/0.237 -> 0.275`), lexical diversity (`D2: 0.677` Dream / `0.628` LLaDA), and non-sequential order (`rho_LTR=0.174 / 0.122`, `H_ord=2.05 / 2.30`) with near-zero repetition (`0.6% / 0.3%`), yet **cannot stop EOS flood** on either model (`Trunc=0.588` Dream / `0.463` LLaDA; `EarlyEOS=0.766 / 0.669`).
   - **Completed Native `BF16` GPU Metrics (`VS_0.5` & True `Corpus GeoMean PPL = exp(mean_nll)` from [phase_a_bf16_eval.json](../../results/phase_a_bf16/all_runs/phase_a_bf16_eval.json)):**
     - **Twin Homogenization Flip:** Under deterministic `entropy` & `Semi-AR B=32`, BOTH post-trained dLLMs homogenize **worse than AR twins** (`Dream-Inst`: `VS_0.5=2.359, Clusters=2.73, CorpGeoPPL=24.64`; `LLaDA-Inst`: `VS_0.5=2.397, Clusters=4.07, CorpGeoPPL=33.85`; `LLaDA Semi-AR`: `VS_0.5=2.328, CorpGeoPPL=8.42`) vs `Qwen-Inst` (`VS_0.5=2.811–3.253, CorpGeoPPL=8.30–9.14`) and `Llama-Inst` (`VS_0.5=2.977–3.464, CorpGeoPPL=6.50–7.43`).
     - **Latent Diversity Proof:** Unlocking position stochasticity (`Probe 3: alg_temp=1.0` & `origin`) jumps **both** dLLMs **above** AR `T=1.0` (`Dream`: `VS_0.5=3.829 / 4.507, CorpGeoPPL=12.87 / 14.66`; `LLaDA`: `VS_0.5=3.765 / 3.878, CorpGeoPPL=19.33 / 14.20`), proving diversity is suppressed at **inference time**, not erased by post-training!
     - **Remaining Before Gate 4:** Stage 0 code/stats fixes + `Task 6` (`A5-2` disentanglement, `A5-3` symmetric **`(ON, ON)`** 2×2 Factorial, `A5-4` decoupled Canvas `(L, T)`). See full end-to-end plan in [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md).
3. **Proposed Method (`PA-AMR`) — PAUSED:**
   Do **not** implement or tune `PA-AMR` until Phase A.5 Gate 4 locks the surviving failure modes and tests the minimal `2×2` factorial (`EOS Suppression × Position Stochasticity`, specifically the `ON + ON` cell).

---

## 2. Verified Root-Cause Audit Ledger

### 2.1. Critical Bug — Dream `entropy` `NaN` Under `float16`

- **Code mechanism:** Upstream Hugging Face `Dream-v0-{Base,Instruct}-7B/generation_utils.py` (`sample_tokens`, lines 85–88) computes:
  $$s_i = \sum_{v \in \mathcal{V}} p_i(v) \log(p_i(v) + 10^{-10})$$
  without upcasting `probs` to `float32`. In `float16` (T4 `NF4 + fp16`), the smallest positive subnormal is $2^{-24} \approx 5.96 \times 10^{-8}$, so $\text{FP16}(10^{-10}) = 0$. When `top_p=0.95` zeroes tail probabilities, $0 \cdot \log(0 + 0) = \text{NaN}$, turning **100% (`12/12`)** of masked positions into `NaN`.
- **Why the logger missed it:** [src/trajectory_logger.py](../../src/trajectory_logger.py#L64-L76) cast `gen_logits.float()` locally to record valid Shannon entropy for logging, but returned raw `logits` (`float16`) back to `diffusion_generate`. Meanwhile [tests/test_dream_hooks.py](../tests/test_dream_hooks.py#L45) only tested `["maskgit_plus", "origin"]`, omitting the default `"entropy"` branch.
- **Direct empirical proof already verified on disk (`results/phase_a_bf16/acc3_fm3_popqa_full`):**
  - On `Dream-Inst PopQA Full (T=64)` (`n=20` trajectories):
    - `NF4 + fp16`: `rho_ltr = 1.0000`, `h_order_bits = 0.0000` (degenerate index-order unmasking `[2, 3, 4, ...]`).
    - **`BF16`** (8-bit exponent preserves `1e-10`): **`rho_ltr = 0.1730`**, **`h_order_bits = 0.3485`** (genuine non-sequential unmasking `[3, 5, 4, 6, 9, 8, ...]`).
  - On `PopQA Full (200q, K=8)` step compression ($T=64 \to 16$):
    - `NF4 + fp16` (bugged LTR-parallel): `Head 0.4363 -> 0.3837`, `Tail 0.1263 -> 0.0688 (-45.5%)`, `dC_wrong: -0.0476 -> +0.0145`.
    - **`BF16` (valid `entropy`):** `Head 0.5025 -> 0.4938 (-1.7%)`, **`Tail 0.1363 -> 0.1325 (-2.8%)`**, **`dC_wrong = -0.0120` (remains negative)**.

### 2.2. Secondary Measurement, Statistical & Reproducibility Defects

| ID | Defect | Verified Location | Mandatory Fix in Phase A.5 |
| :--- | :--- | :--- | :--- |
| **D1** | **LEM `ΔC_wrong` temperature/top-p mismatch:** Dream logs `p_unmask` at `T=1.0` raw softmax; LLaDA logs `p_unmask` at `T=0.6, top_p=0.95`, while `compute_leave_entity_masked_prob` evaluates at `T=1.0` raw softmax (causing artificial `~-0.30` negative offset on LLaDA). | [llada_sampler.py](../../src/llada_sampler.py#L50-L60), [trajectory.py](../../src/metrics/trajectory.py#L198-L200) | Explicitly separate $p^{\text{raw}} = \text{softmax}(z)$ (used for ALL trajectory & LEM diagnostics across both models) from $p^{\text{sample}} = \text{TopP}(\text{softmax}(z/\tau))$ (used for sampling). |
| **D2** | **LEM "entity span" heuristic:** Hardcoded to first `min(active_len, 6)` generated tokens rather than actual predicted entity span. | [run_benchmark.py](../../scripts/run_benchmark.py#L282-L287) | Implement `extract_entity_token_span(...)` aligning the cleaned answer entity tokens (stripping leading boilerplate/prefixes) before running LEM. |
| **D3** | **Dataset `GeoMean PPL` Jensen bias:** Takes arithmetic mean across questions of per-question geometric means ($\frac{1}{N}\sum_i g_i \ge \exp(\overline{\text{NLL}})$), leaving metric outlier-sensitive. | [evaluate_run.py](../../scripts/evaluate_run.py#L183-L185), [L253](../../scripts/evaluate_run.py#L253) | Compute true corpus-level `corpus_geomean_ppl = exp(mean(all_valid_nlls))` and bootstrap CI in NLL space before exponentiating; keep `median_ppl` alongside. |
| **D4** | **Missing interaction tests (DiD):** Tests `Base->Inst` separately for AR and dLLM (and `T64->T16` separately for Head and Tail) without testing $\Delta_{\text{AR}} - \Delta_{\text{dLLM}}$ or $\Delta_{\text{Tail}} - \Delta_{\text{Head}}$. Also `FM-3` NF4 `R-THR CI_high = 0.875` exceeded Card A2-1's `< 0.85` gate. | [analyze_phase_a.py](../../scripts/analyze_phase_a.py#L59-L147) | Add paired Difference-in-Differences permutation tests for `CovQA` & `InfChat` (`dLLM` vs `AR`) and `PopQA` (`Tail` vs `Head`, both absolute and relative/GLMM interaction). Enforce strict pre-committed gates. |
| **D5** | **Over-broad Pareto & thin refusal/canvas evidence:** "Pareto dominates Qwen" ignored lower `CovQA Precision@8` (`0.627` vs `0.793`) and `PopQA Head` (`0.500` vs `0.619`); `75–78%` refusal was on `4` cherry-picked prompts; Probe 2 had `n=5` at `L=256` vs `n=10` at `L<=128` and coupled `L=T`. | [analyze_deep_cpu.py](../../scripts/analyze_deep_cpu.py#L77), [PHASE_A_FINAL_DIAGNOSTIC_REPORT.md](PHASE_A_FINAL_DIAGNOSTIC_REPORT.md#L162-L167) | Scope Pareto claims strictly to `(VS_0.5, Corpus GeoMean PPL)`; measure Spurious Refusal over the full harmless subset of `INFINITY-CHAT100`; run Probe 2 on identical prompts with decoupled `(L, T)` using `TruncRate` & `ActLen`. |
| **D6** | **Resume seed mutation:** `seed = base_seed + idx * 100 + chunk_idx` indexes `pending` instead of `all_items`, mutating seeds after interruption. | [run_benchmark.py](../../scripts/run_benchmark.py#L135-L200) | Compute deterministic per-item seed from fixed `orig_idx` in `all_items` (or stable SHA-256 hash of `item["id"]`). |
| **D7** | **Reproducibility & Human Audit gaps:** Hardcoded `/home/tuantb/diffusion_collapse` in 7 `.sh` scripts, no `requirements.txt`, frozen data/eval JSONs ignored by git, and Wave A3 is purely rule-based (no human annotators / Krippendorff's $\alpha$). | [scripts/](../../scripts/), [.gitignore](../.gitignore), [generate_phase_a_report_artifacts.py](../../scripts/generate_phase_a_report_artifacts.py#L124-L143) | Parameterize `WORKDIR` dynamically, add pinned `requirements.txt` & model revision manifest, document `prepare_datasets.py` + SHA-256 checksums, and schedule real dual-annotator Wave A3 (`n=120–150`, $\alpha$) after Gate 4. |

---

## 3. Empirical Status Matrix (Complete 35-Run Native `BF16` Readout)

| Research Claim / Phenomenon | Old Phase A (NF4+fp16) | Complete Native `BF16` (`results/phase_a_bf16/all_runs/`) | Final Gate 2A Decision |
| :--- | :--- | :--- | :--- |
| **Dream AR-lock (`rho_LTR=1.0`) & AR-init vs From-scratch dichotomy** | Claimed | **Refuted:** `Dream-Inst entropy` has `rho=0.636`, `H_ord=0.64`, `Trunc=0.808`, `Sub=0.192` (collapses even harder than `LLaDA`) | **RETRACT** — replace with *Unified Cross-Architecture Collapse* across both `Dream` & `LLaDA` |
| **FM-3 (`PopQA` Asymmetric Tail Collapse at `T=64->16`)** | Claimed on Dream (`-45.5%`) | **Refuted on BOTH:** Dream `R-THR=0.990 [0.837, 1.124]` (`dTail p=0.874`); LLaDA `R-THR=1.092 [0.930, 1.298]` (`dTail p=0.746`) | **DROP FM-3** from main claims (report as concise negative control + note `fp16` LTR artifact) |
| **Twin Control: dLLM > AR post-training `CovQA` resistance** | Claimed (no DiD test) | **Not supported:** DiD `Dream vs Qwen`: `p=0.255` (`T=0.6`), `p=1.000` (`T=1.0`); `LLaDA vs Llama`: `p=0.281`; deterministic dLLMs (`0.146–0.150`) < tuned AR (`0.196–0.338`) | **REFRAME** — deterministic dLLM decoding suppresses coverage below tuned AR; stochastic unmasking (`origin` / `alg_temp=1.0`: `0.275–0.338`) is required to unlock multi-answer recall |
| **FM-4 (`Early EOS Backward Flood` on Post-Trained dLLMs)** | Seen on LLaDA & Dream `maskgit+` | **Confirmed UNIVERSALLY on BOTH models across ALL deterministic samplers:** `Dream entropy` (`Trunc=0.808, Sub=0.192`, `fewshot 0.954`), `Dream maskgit+` (`0.912`), `LLaDA entropy` (`0.696`, `fewshot 0.929`), `LLaDA maskgit+` (`0.700`); Base models stay clean (`0.004–0.033`) | **CORE PILLAR #1** — headline phenomenon of the paper |
| **FM-4 (`Secondary 4-gram Repetition Trap` under `eos_suppress_frac=0.35`)** | Seen in Probe 1 | **Confirmed UNIVERSALLY on BOTH models:** `Trunc -> 0.000`, while `4-gram repeat` jumps `0.0% -> 23.0%` (`Dream maskgit+ eos35`) and `0.2% -> 10.4%` (`LLaDA entropy eos35`) | **CORE PILLAR #2** — proves naive EOS blocking transmutes collapse into repetition |
| **FM-4 (`Position Stochasticity alg_temp=1.0`)** | LLaDA only (Dream crashed in fp16) | **Confirmed UNIVERSALLY on BOTH models:** `CovNR -> 0.275`, `D2 -> 0.677 / 0.628`, `4-gram rep = 0.6% / 0.3%`, `rho -> 0.174 / 0.122`, yet still `Trunc = 0.588 / 0.463` | **CORE PILLAR #3** — directly motivates testing **`(ON, ON)` 2×2 Factorial** (`A5-3`) on BOTH models |
| **Canvas Length Trap (`Probe 2`)** | Mixed `n=5/10`, `L=T` | Not yet run in `BF16` | Run decoupled `(L, T)` on identical `n=15` prompts (`A5-4`) |

---

## 4. Phase A.5 Four-Gate Decision Framework (Unlock Criteria for Phase B)

Phase A.5 progresses strictly through four sequential gates. **No Phase B method coding or Full `445q` sweep may begin until Gate 4 is signed off.**

1. **Gate 1 — Numerical Integrity (`Stage 0`, Card `A5-0`):**
   - 8/8 numerical validity checks pass (`pytest` green across `FP16`/`BF16`/`FP32` for `entropy`, `maskgit_plus`, `topk_margin`, `origin`, `semi_ar_b32`, both `alg_temp=0` and `alg_temp>0`).
   - `p_raw` vs `p_sample` cleanly separated in trajectory logging & LEM; true entity-span LEM implemented; `Corpus GeoMean PPL` fixed; resume seed invariance proven by unit test; T4 VRAM peak verified `<= 12.5 GB` with `logits.float()`.
2. **Gate 2 — Native `BF16` Phenomenon Readout (`Stage 1`, Cards `A5-1` & `A5-2`):**
   - All 35 runs in `results/phase_a_bf16/` evaluated with fixed `Corpus GeoMean PPL` and DiD tests, plus compact `A1/A2/A3` disentanglement (`NF4+FP32` vs `BF16+FP32` vs `BF16+Explicit LTR`).
   - Classifies `Dream` cleanly into **Scenario B** (*AR-lock disappears, but inference-time collapse — Early EOS flood and/or greedy commitment homogenization — persists on Dream & LLaDA*) vs **Scenario C** (*valid `entropy` on Dream avoids collapse, confining severe collapse to `maskgit+`/`topk_margin` and `LLaDA`*).
3. **Gate 3 — Mechanistic & Causal Validity (`Stage 2–3`, Cards `A5-3`, `A5-4`, `A5-5`):**
   - **2×2 Factorial (`EOS Suppression × Position Stochasticity`)** completed on both `Dream-Inst` and `LLaDA-Inst` (`BF16+FP32`), answering whether `(ON, ON)` resolves both Early EOS Flood and Secondary Repetition Trap.
   - **Decoupled Canvas `(L, T)`** completed on identical prompts.
   - **FM-3 decision locked:** Either verified under valid non-bugged decoding with standardized `p_raw` entity-span LEM + GLMM interaction, **or formally dropped/narrowed** to keep the paper focused and airtight.
4. **Gate 4 — Scope Freeze (`PROBLEM_SCOPE_V3.md`):**
   - Publish `docs/PHASE_A5_REVALIDATION_REPORT.md` and `docs/PROBLEM_SCOPE_V3.md` specifying the exact surviving diagnostic narrative, updated ACL 2027 novelty positioning (beyond LLaDA's known `<|eot_id|>` heuristic), and empirically grounded design requirements for Phase B.
