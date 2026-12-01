# Diffusion Collapse — Master End-to-End Execution Roadmap (Phase A.5 → ACL 2027 Submission)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Last Updated:** `2026-12-01` (Post-35-Run Native `BF16` Evaluation Readout: [phase_a_bf16_eval.json](../../results/phase_a_bf16/all_runs/phase_a_bf16_eval.json))
> **Governing Phase A.5 Docs:** [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md) | [PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md) | [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)

---

## 0. Current Baseline Truth (Verified from 35 Native `BF16` Modal Runs)

All `35/35` Phase A native `BF16` runs and unified GPU evaluation (`Mistral-7B-v0.3` NLL + `BAAI/bge-m3` `VS_0.5`) have finished on Modal `A100-40GB` (`results/phase_a_bf16/all_runs/`). Extracting true **Corpus GeoMean PPL** ($\exp(\overline{\text{NLL}})$) alongside `VS_0.5` establishes the exact empirical starting point for all remaining work:

| Model & Regime (`BF16`, `K=8`) | `CovQA NormRec` | `InfChat VS_0.5` | `Clusters` | `Corpus GeoPPL` | `Distinct-2` | `4-gram Rep` | `ActLen` | `Trunc` | `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B-Inst` (`T=0.6 / 1.0`)** | `0.150 / 0.196` | `2.811 / 3.253` | `14.13 / 16.30` | **`8.30 / 9.14`** | `0.521 / 0.625` | `0.5% / 0.3%` | — | — | — |
| **`Llama-3.1-8B-Inst` (`T=0.6 / 1.0`)** | `0.242 / 0.338` | `2.977 / 3.464` | `15.73 / 20.07` | **`6.50 / 7.43`** | `0.521 / 0.652` | `0.7% / 0.6%` | — | — | — |
| `Dream-7B-Base (entropy)` | `0.175` | `3.247` | `6.50` | `13.30` | `0.513` | `1.2%` | `115.9` | `0.033` | `0.672` |
| **`Dream-7B-Inst (entropy)`** | `0.146` | **`2.359`** | **`2.73`** | **`24.64`** | `0.362` | `0.0%` | **`12.8`** | **`0.808`** | `0.636` |
| `Dream-7B-Inst (semi_ar_b32)` (`fm4`) | `0.212` | `2.317` | `4.30` | `14.59` | `0.443` | `0.0%` | `24.8` | `0.588` | `0.718` |
| `Dream maskgit+ eos35` *(Probe 1)* | `0.200` | `2.825` | `13.50` | `3.11` *(loop)* | `0.349` | **`23.0%`** | `126.9` | `0.000` | `0.448` |
| **`Dream entropy alg_temp=1.0`** *(Probe 3)* | **`0.275`** | **`3.829`** | `10.10` | `12.87` | **`0.677`** | `0.6%` | `39.8` | **`0.588`** | `0.174` |
| `Dream origin` (`fm4`) | `0.287` | `4.507` | `14.40` | `14.66` | `0.765` | `0.5%` | `55.6` | `0.388` | `0.006` |
| `LLaDA-8B-Base (entropy)` | `0.192` | `3.045` | `5.00` | `13.99` | `0.538` | `0.7%` | `125.7` | `0.004` | `0.889` |
| **`LLaDA-8B-Inst (entropy)`** | `0.150` | **`2.397`** | **`4.07`** | **`33.85`** | `0.477` | `0.3%` | **`30.1`** | **`0.696`** | `0.586` |
| `LLaDA-8B-Inst (semi_ar_b32)` | `0.167` | **`2.328`** | `7.47` | **`8.42`** | `0.410` | `1.8%` | `74.3` | `0.267` | `0.819` |
| `LLaDA entropy eos35` *(Probe 1)* | `0.263` | `3.419` | `21.10` | `3.76` *(loop)* | `0.510` | **`10.4%`** | `127.5` | `0.000` | `0.512` |
| **`LLaDA entropy alg_temp=1.0`** *(Probe 3)* | **`0.275`** | **`3.765`** | `10.60` | `19.33` | **`0.628`** | `0.3%` | `50.9` | **`0.463`** | `0.122` |
| `LLaDA origin` (`fm4`) | `0.338` | `3.878` | `12.40` | `14.20` | `0.643` | `0.1%` | `55.5` | `0.325` | `0.018` |

**Core Thesis Locked by `BF16` Data (Unified Scenario B):**
- Standard deterministic dLLM decoding (`entropy`, `maskgit+`, `topk_margin`, and `Semi-AR B=32`) **homogenizes post-trained outputs WORSE than AR twins** (`VS_0.5 = 1.81–2.40` vs `2.81–3.46` AR) due to **Early EOS Backward Flood** (`Trunc = 70%–95%`).
- Yet post-trained dLLM weights **preserve higher latent semantic diversity than AR twins**, as proven when position stochasticity is unlocked (`alg_temp=1.0` / `origin`: `VS_0.5 = 3.77–4.51` vs `3.25–3.46` AR `T=1.0`, `CovQA NormRec -> 0.275–0.338`).
- Naive EOS suppression (`Probe 1`) transmutes truncation into a **Secondary 4-gram Repetition Trap** (`23.0%` Dream, `10.4%` LLaDA), while pure position stochasticity (`Probe 3`) leaves **`46%–59%` truncation** and elevated PPL (`12.87–19.33` vs `6.50–9.14` AR).
- **Retracted/Dropped:** Dream AR-lock, `AR-init vs From-scratch` dichotomy, `dLLM > AR` post-training `CovQA` resistance (DiD `p = 0.255–1.000`), and `FM-3` (`PopQA Full BF16` `R-THR = 0.990 / 1.092`, `p > 0.64`).

---

## 1. End-to-End Phase Summary & Budget Overview

| Phase | Objective | Est. Duration | Est. Modal Budget (`$90` pool, `~$72` left) | Hard Exit Gate |
| :--- | :--- | :---: | :---: | :--- |
| **Phase A.5 (Remaining)** | Stage 0 code/stats/repro fixes + CPU `Corpus GeoMean PPL` & DiD stats on 35 `BF16` runs + `2×2` Factorial `(ON, ON)` & Decoupled Canvas `(L, T)` + `PROBLEM_SCOPE_V3.md` | **`~3 – 4 giờ`** | **`~$3.5 – $4.5`** | **Gate 4:** `PROBLEM_SCOPE_V3.md` frozen; `(ON, ON)` benchmark established |
| **Phase B (Method Pilot)** | Design & ablate training-free **iso-NFE** decoding controller beating `Semi-AR B=32`, static samplers, `(ON, ON)`, and 2025–2026 baseline (`ReMDM-cap` / confidence-threshold) on `Dream-Inst` & `LLaDA-Inst` | **`1.5 – 2 ngày`** | **`~$6 – $10`** | **Gate B:** Strict Pareto win on `(VS_0.5, Corpus GeoPPL, TruncRate, 4-gram Rep)` at equal NFE on BOTH dLLMs |
| **Phase C (Full `445q` + Human Audit)** | Consolidated **Full `445q` `BF16+FP32`** sweep across 3 Modal accounts + Dual-Annotator Human Audit (`n=120–150`, Krippendorff's $\alpha$) | **`1 ngày`** *(4–6h GPU + 4h human)* | **`~$30 – $45`** | **Gate C:** Full 445q Tables 1–3 with Holm-Bonferroni CIs + $\alpha \ge 0.70$ |
| **Phase D (Paper & Artifact Release)** | Publication figures (`300 DPI`), ACL 2027 LaTeX manuscript, camera-ready reproducibility package | **`2 – 3 ngày`** | **`$0`** | **Gate D:** Submission-ready PDF + clean repo tag |

---

## 2. Detailed Plan: Phase A.5 Remaining Execution (`~3 – 4 giờ`)

*(Exact TDD details in [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md); summary execution sequence below.)*

### Step A5-S1: Stage 0 — Code, Metrics, Tests & Reproducibility (`~1.5 – 2 giờ`, CPU + 10m T4)
1. **Sampler Numerical Integrity (`FP32`):**
   - `src/trajectory_logger.py`: return `logits.float()` in `logits_hook` (eliminates `fp16` `1e-10 -> 0` `NaN` and `alg_temp > 0` multinomial crash).
   - `src/llada_sampler.py`: compute `neg_entropy` via `torch.special.xlogy`; store raw `T=1.0` probabilities ($p^{\text{raw}}$) in `unmask_probs` while sampling from $p^{\text{sample}}$ (`T, top_p`); add `alg="explicit_ltr"`.
   - `src/model_loader.py`: add `alg="explicit_ltr"` for Dream (`A3` control).
2. **Metric & Statistical Fixes:**
   - `src/metrics/fluency.py` & `scripts/evaluate_run.py`: add true `corpus_geomean_ppl = exp(mean(all_valid_nlls))` with NLL-space bootstrap CI, plus `fourgram_repeat_frac` and full-harmless `spurious_refusal_rate`.
   - `src/metrics/stats.py` & `scripts/analyze_phase_a.py`: add `paired_did_permutation_test` (`dLLM` vs `AR` on `CovQA` & `InfChat`) and `unpaired_diff_permutation_test` (`Tail` vs `Head`).
   - `scripts/run_benchmark.py`: anchor per-item seed to `item["id"]` / `all_items` index so interrupted resumption is 100% seed-invariant.
3. **Reproducibility & Tests:**
   - Expand `tests/test_dream_hooks.py` (add `"entropy"`, `"topk_margin"`, `alg_temp=1.0`, `FP16`/`BF16`/`FP32` NaN-free + distribution-sensitive ranking checks) and create `tests/test_phase_a5_revalidation.py`.
   - Create pinned `requirements.txt`, remove all hardcoded `/home/tuantb/diffusion_collapse` in `scripts/*.sh`, verify `pytest -q` 100% green + local T4 R2 VRAM check (`<= 12.5 GB`).

### Step A5-S2: CPU Re-Aggregation of 35 Completed `BF16` Runs (`~10 phút`, `$0` GPU!)
- Because `results/phase_a_bf16/all_runs/phase_a_bf16_eval.json` already holds `mean_nll`, `median_ppl`, and `vs_0.5` for all 40 run folders, run updated `scripts/analyze_phase_a.py` locally on CPU to emit **`results/phase_a_bf16/phase_a5_bf16_stats.json`** (exact `Corpus GeoMean PPL`, `4-gram Repeat%`, and paired DiD tests across all 35 runs — zero GPU re-scoring needed!).

### Step A5-S3: Stage 1B + Stage 2 Modal `BF16+FP32` Runs (`~45 – 60 phút` wall-clock parallel, `~$3.5 – $4.5`)
Execute 3 parallel suites reusing Modal volume `diffusion-collapse-bf16` (plus 1 quick local T4 run):
- **`tdphuc-work` (`~20m`, `~$0.8`) — Disentanglement (`A5-2`):**
  - `a2_dream_inst_bf16_fp32_entropy` (`fm4_30`, `30q`, `K=8`) — verifies `BF16` 7-bit mantissa vs `FP32` sampler.
  - `a3_dream_inst_bf16_explicit_ltr_s64` (`fm4_30`, `30q`) & `a3_dream_inst_bf16_explicit_ltr_popqa_s16` (`PopQA pilot 40q`, `T=16`) — proves legacy `fp16` LTR artifact directly.
  - *(Local T4 in parallel, `~15m`, `$0`: `a1_dream_inst_nf4_fp32_entropy` on `fm4_30`.)*
- **`phuclk30` (`~30m`, `~$1.4`) — Dream Symmetric 2×2 Factorial + Decoupled Canvas (`A5-3`, `A5-4`):**
  - 2×2 missing cells (`fm4_30` CovQA+InfChat `20q`, `K=8`): `fact_dream_entropy_eos35_algtemp00`, **`fact_dream_entropy_eos35_algtemp10` (`ON+ON`)**, `fact_dream_maskgit_eos00_algtemp10`, **`fact_dream_maskgit_eos35_algtemp10` (`ON+ON`)**.
  - Decoupled Canvas on identical `n=15` InfChat prompts (`Dream-Inst entropy`, `K=8`): Fixed `T=64` (`L ∈ {64, 128, 256}`) + Matched `L=T` (`L ∈ {32, 64, 128, 256}`).
- **`no1ceboy` (`~30m`, `~$1.5`) — LLaDA Symmetric 2×2 Factorial + Decoupled Canvas (`A5-3`, `A5-4`):**
  - 2×2 missing cells (`20q`, `K=8`): **`fact_llada_entropy_eos35_algtemp10` (`ON+ON`)**, `fact_llada_maskgit_eos35_algtemp00`, `fact_llada_maskgit_eos00_algtemp10`, **`fact_llada_maskgit_eos35_algtemp10` (`ON+ON`)**.
  - Decoupled Canvas on identical `n=15` InfChat prompts (`LLaDA-Inst entropy`, `K=8`): Fixed `T=64` (`L ∈ {64, 128, 256}`) + Matched `L=T` (`L ∈ {32, 64, 128, 256}`).
- Run `evaluate_run.py --compute-ppl --precision bf16` (`~10–15m` on `no1ceboy`, `~$0.5`) on the new Phase A.5 directories.

### Step A5-S4: Gate 4 Freeze (`~1 giờ`, CPU)
- Generate `docs/PHASE_A5_REVALIDATION_REPORT.md` and lock **`docs/PROBLEM_SCOPE_V3.md`**:
  - Locks surviving diagnostic story (Sections 1–4 of the paper).
  - Locks the **exact residual weakness of naive `(ON, ON)`** (e.g., elevated `Corpus GeoMean PPL`, late-step incoherence, or `CovQA` precision tradeoff) that Phase B must solve.

---

## 3. Detailed Plan: Phase B — Training-Free Decoding Controller (`1.5 – 2 ngày`, `~$6 – $10`)

**Core Rule:** Do NOT begin Phase B coding until Gate 4 locks the exact `(ON, ON)` empirical benchmark.

### Step B1: Method Design & Experiment Card (`R0`, `~2 giờ`)
Design a clean, principled **iso-NFE, training-free** decoding controller (`src/phase_aware_sampler.py`, unified for both `Dream-7B` and `LLaDA-8B` in `FP32` sampler arithmetic) grounded directly in Phase A.5's verified mechanisms:
1. **Adaptive Early-Phase EOS Gating (not a crude hard cliff):** Suppresses EOS only while prefix content is uncommitted (or via smooth schedule $w_{\text{eos}}(t)$ over early fraction $\alpha_{\text{eos}}$), preventing Early EOS Backward Flood & Canvas Length Trap without forcing degenerate padding at the end of short answers.
2. **Phase-Annealed Position Exploration ($\tau_{\text{alg}}(t)$):** Starts with high stochasticity $\tau_{\text{alg}}(0) = \tau_{\max}$ (e.g. `1.0`–`1.2`) during the early structural commitment phase to break greedy 4-gram repetition loops and unlock latent multi-answer/semantic diversity (`VS_0.5 >= 3.8`, `CovQA >= 0.28`), then **anneals smoothly** ($\tau_{\text{alg}}(t) \to 0$) during the late refinement phase so final surface realization achieves low **`Corpus GeoMean PPL` (`<= 10–12`)** and high `CovQA Precision@8`!
3. **Optional Iso-NFE Anti-Repetition / Margin Guard (if ablation shows value):** Local n-gram/token-repetition penalty or annealed margin scoring inside the late phase, strictly keeping total forward passes $== T$ (**zero extra NFE**).

### Step B2: Locked Baselines & Ablation Matrix (Strict Iso-NFE, `BF16+FP32`)
Every baseline runs on identical prompts, `K=8`, `seed=42`, equal NFE:
1. **Static dLLM baselines:** `entropy`, `maskgit_plus`, `topk_margin`, `origin`.
2. **Heuristic block baseline:** `Semi-AR Block (B=32)` (official LLaDA-Instruct standard).
3. **Causal single-factor & naive combination baselines (from Phase A.5):** `EOS-suppress only (Probe 1)`, `alg_temp=1.0 only (Probe 3)`, and **`Fixed (ON, ON)`** (hardest internal baseline!).
4. **External 2025–2026 training-free baseline:** `ReMDM-cap` (iterative remasking at equal total NFE budget) and/or confidence-threshold parallel decoding.
5. **Ablations of our method:** *(a)* w/o EOS gating, *(b)* w/o temperature annealing (fixed $\tau_{\text{alg}}$), *(c)* w/o late-phase refinement / margin switch.
6. **AR Reference Curve:** `Qwen2.5-7B-Inst` & `Llama-3.1-8B-Inst` (`T ∈ {0.6, 0.8, 1.0}`).

### Step B3: R1–R5 Pilot Ladder (`~1 ngày`, `~$6–$10` on Modal A100)
- **R1–R2 (CPU + local T4):** Unit tests verifying exact iso-NFE (`forward_calls == T`), zero NaNs, finite trajectories, `VRAM <= 12.5 GB` (T4) / `<= 22.5 GB` (A100).
- **R4 (`fm4_30`, `30q`, `K=8`):** Hyperparameter sensitivity check on `Dream-Inst` & `LLaDA-Inst` (≤ 3–4 principled settings, no test-set overfitting; use `pilot` dev slice and reserve `full` non-pilot questions as unseen held-out test!).
- **R5 (`pilot 100q`, `K=8`):** Full comparison against all baselines + ablations on BOTH `Dream-Inst` and `LLaDA-Inst`.
- **Gate B Promotion Criterion:** On BOTH `Dream-Inst` and `LLaDA-Inst`:
  - `TruncRate < 0.05` AND `4-gram Repeat < 2%` (`Distinct-2 >= 0.60`),
  - Strictly dominates **`Semi-AR B=32`** on `VS_0.5` (`Δ >= +1.0`, `p_holm < 0.01`) and `CovQA NormRecall@8` at comparable or better `Corpus GeoMean PPL`,
  - Strictly dominates **naive `(ON, ON)`** on `Corpus GeoMean PPL` (`-15%` to `-30%`) and/or `CovQA Precision@8` without losing `VS_0.5`,
  - Matches or exceeds `AR T=1.0` on `VS_0.5` while preserving competitive `Corpus GeoMean PPL`.

---

## 4. Detailed Plan: Phase C — Full `445q` `BF16+FP32` Sweep & Dual-Annotator Human Audit (`1 ngày`)

### Step C1: Consolidated Full `445q` `BF16+FP32` Sweep on 3 Modal Accounts (`~4 – 6 giờ` wall-clock, `~$30 – $45`)
Run **once** with Stage 0 seed-invariant `BF16+FP32` code across all `445` frozen questions (`CoverageQA 145` + `in_105_core`, `PopQA 200`, `INFINITY-CHAT100 100`, `K=8`):
- **Account 1 (`tdphuc-work`, `~4–5h`, `~$11–$13`):** `Dream-7B` Base/Inst (`entropy`, `origin`, `maskgit+`, `semi_ar_b32`, `(ON, ON)`, **Our Method**) + `Qwen2.5-7B` Base/Inst (`T=0.6, 0.8, 1.0`, `open_fewshot`).
- **Account 2 (`no1ceboy`, `~5–6h`, `~$13–$15`):** `LLaDA-8B` Base/Inst (`entropy`, `origin`, `maskgit+`, `semi_ar_b32`, `(ON, ON)`, **Our Method**) + `Llama-3.1-8B` Base/Inst (`T=0.6, 0.8, 1.0`, `open_fewshot`).
- **Account 3 (`phuclk30`, `~3–4h`, `~$8–$10`):** External baseline (`ReMDM-cap`), Method Ablations (`100q` `InfChat` + `145q` `CovQA`), and Unified `evaluate_run.py --compute-ppl --precision bf16` (`Mistral-7B-v0.3` + `BAAI/bge-m3`).
- *(Note: Every single account remains safely inside its `$30` monthly free credit ceiling — total `Billed Cost = $0.00`!)*

### Step C2: Dual-Annotator Human Audit (`n = 120 – 150` stratified responses, `~4 giờ` human effort)
Replaces the temporary rule-based Wave A3 check to meet ACL 2027 rigor:
- Export blinded CSV (`scripts/export_human_audit.py`) sampling `n = 150` responses across `5` regimes (`entropy`, `Semi-AR B=32`, `Probe 1`, `Probe 3 / (ON, ON)`, `Our Method`) × `2` dLLMs on `INFINITY-CHAT100`.
- Two independent annotators score each blinded response on:
  1. **Outcome class:** `{Substantive, Truncated Stub, Spurious Refusal, Degenerate Repetition / Junk}`
  2. **Coherence / Fluency (1–5 Likert)** (validates correlation against `Mistral-7B-v0.3` NLL)
- Compute **Krippendorff's $\alpha$** (target $\alpha \ge 0.70$) + confusion matrix vs automated `classify_open_outcome` and Spearman correlation vs `Mistral-7B-v0.3` PPL.

---

## 5. Detailed Plan: Phase D — ACL 2027 Paper Drafting & Reproducibility Release (`2 – 3 ngày`)

### Proposed ACL 2027 Special Theme Paper Outline (8 Pages + Appendix)
1. **Section 1 — Introduction:** The *Diffusion Homogenization Paradox*: post-trained dLLMs (`Dream-7B`, `LLaDA-8B`) actually homogenize *worse* than AR twins under standard deterministic decoding despite preserving higher latent semantic diversity in their weights.
2. **Section 2 — Experimental Setup & Neutral Evaluation Protocol:** Twin pairs (`Dream/Qwen2.5`, `LLaDA/Llama-3.1`), `445q` frozen suite (`CoverageQA`, `PopQA-Stratified`, `INFINITY-CHAT100`), neutral `Mistral-7B-v0.3` Corpus GeoMean PPL + `BAAI/bge-m3` `VS_0.5` + Holm-Bonferroni & DiD stats.
3. **Section 3 — Diagnosing Universal Greedy-Commitment Collapse:**
   - *3.1 Twin Control & AR Temp Sweep (Main Table 1):* Deterministic dLLMs trail AR; stochastic unmasking unlocks latent diversity exceeding AR `T=1.0`.
   - *3.2 Early EOS Backward Flood & Decoupled Canvas Length Trap (Figure 1–2).*
   - *3.3 Failure Transmutation (`2×2` Factorial):* EOS suppression trades truncation for **Secondary 4-gram Repetition Trap**; position stochasticity restores diversity/coverage without repetition but cannot stop EOS flood; `(ON, ON)` interaction analysis.
   - *3.4 Negative Controls:* Parallel step compression (`PopQA Full 200q`: no Tail collapse under valid `BF16` entropy; brief technical note on `fp16` `entropy` `NaN` pitfall for practitioners!).
4. **Section 4 — Phase-Aware Training-Free Decoding Controller (Phase B Method):** Formal formulation under strict iso-NFE.
5. **Section 5 — Main Results, Ablations & Human Validation (Main Tables 2–3, Figure 3–4):** Full `445q` `BF16+FP32` results on `Dream-7B` & `LLaDA-8B`, ablations, external baseline (`ReMDM-cap`), and dual-annotator Krippendorff's $\alpha$ audit.
6. **Section 6 — Related Work, Limitations & Ethics Statement.**

### Reproducibility & Release Checklist (Before Submission)
- [ ] `requirements.txt` + exact Hugging Face model commit SHAs pinned in `configs/r6_protocol.yaml`.
- [ ] Zero hardcoded local paths (`grep "/home/tuantb"` returns 0).
- [ ] `scripts/prepare_datasets.py` reproduces `data/frozen/manifest.json` SHA-256 checksums.
- [ ] `pytest -q` passes 100% including 8/8 numerical validity checks and resume seed invariance.
- [ ] All summary evaluation JSONs, figure generation scripts, and blinded human-audit protocol committed cleanly to git.
