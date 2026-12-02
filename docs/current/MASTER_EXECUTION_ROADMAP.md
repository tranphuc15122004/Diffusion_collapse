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

**Core Rule:** Gate 4B is closed (**Scenario A/B — Strong Conditional GO** via `PROBLEM_SCOPE_V3.1.md`). Begin Phase B design strictly against V3.1 metrics at both `T = L` and parallel `T = L/2`.

### Step B1: Method Design & Experiment Card (`R0`, `~2 giờ`)
Design a clean, principled **iso-NFE, training-free** decoding controller (`src/phase_aware_sampler.py`, unified for both `Dream-7B` and `LLaDA-8B` in `FP32` sampler arithmetic) grounded directly in Phase A.5+ verified mechanisms (`WS-1` through `WS-3`):
1. **Prefix-Sufficiency / Commitment-Risk EOS Gating (not a blind fixed-fraction cliff):** Suppresses premature EOS at early uncommitted states (eliminating the `+66.8 pp` prefix EOS spillover observed in `WS-3`) while allowing natural termination once prefix syntax/content stabilizes, breaking `ActLen = 126` saturation on short answers (`infchat_032`, `infchat_035`).
2. **Multi-Step Early Position Exploration ($\tau_{\text{alg}}(t)$):** `WS-2d` proved `first_step` fails (`Rep4 = 21.3%`) while `high_to_low` ($\widetilde{H}_\pi = 0.660\text{–}0.685$) strictly beats time-reversed `low_to_high` ($\widetilde{H}_\pi = 0.605\text{–}0.610$). Thus start with multi-step early position exploration before smoothly refining late commitments, without forcing repetition.
3. **Zero-Overhead Local Repetition Guard (if ablation shows residual repeat at `T = L/2`):** Strictly keep total forward passes $== T$ (**zero extra NFE**) across both `T = L` and parallel `T = L/2`.

### Step B2: Locked Baselines & Ablation Matrix (Strict Iso-NFE, `BF16+FP32`, Tested at BOTH `T=L` and `T=L/2`)
Every baseline runs on identical prompts, `K=8`, `seed=42`, equal NFE:
1. **Static & Order Baselines:** `entropy`, `maskgit_plus`, `tpp`, `egi`, `origin`, and **`Explicit LTR`** (at both `T = L` and `T = L/2`).
2. **Heuristic & External 2025–2026 Training-Free Baselines:** `Semi-AR Block (B=32)`, **`DAEDAL`** (ICLR 2026), `ReMDM-cap` (and/or Survival-Guided EOS control if clean port is verified).
3. **Causal Ablations from Phase A.5+:** `Fixed (ON, ON)`, `High-to-Low + eos35`, plus ablations of each controller component.
4. **AR Reference Curve:** `Qwen2.5-7B-Inst` & `Llama-3.1-8B-Inst` (`T ∈ {0.6, 0.8, 1.0}`).

### Step B3: R1–R5 Pilot Ladder (`~1 ngày`, `~$6–$10` on Modal A100)
- **R1–R2 (CPU + local T4):** Unit tests verifying exact iso-NFE (`forward_calls == T`), zero NaNs, finite trajectories, `VRAM <= 12.5 GB` (T4) / `<= 22.5 GB` (A100).
- **R4 (`fm4_30` dev split, `30q`, `K=8`):** Hyperparameter verification on `Dream-Inst` & `LLaDA-Inst` (≤ 3–4 principled settings, zero overfitting; `fm4_30` is locked as dev/diagnostic data while `non-fm4_30` questions in `445q` remain unseen held-out test!).
- **R5 (`pilot 100q`, `K=8`, `T=L` and `T=L/2`):** Full comparison against all baselines + ablations on BOTH `Dream-Inst` and `LLaDA-Inst`.
- **Gate B Promotion Criterion (V3.1):** On BOTH `Dream-Inst` and `LLaDA-Inst` at strict **iso-NFE**:
  - `TruncRate < 0.05`, `SpuriousRefusal <= 0.05`, `4-gram Repeat < 0.02`, **`CleanValid% >= 0.85`** (`Distinct-2 >= 0.60`),
  - **`ValidPair Diversity (Clean) >= 0.15`** (strictly beating `(ON, ON)` `0.082–0.119`, `DAEDAL` `0.039–0.090`, `EGI` `0.071–0.084`, and `Parallel Explicit LTR` `0.096–0.097`) with common-support `ValidVS m=4` matching/exceeding `AR T=1.0`,
  - **`CovQA NormRecall@8 >= 0.27`** (Dream) and **`>= 0.32`** (LLaDA),
  - **`Prompt-Macro GeoPPL`** reported as a **diagnostic fluency guardrail** (no hard target ceiling/reduction against loop-deflated `(ON, ON)`!).

---

## 4. Detailed Plan: Phase C — Full `445q` `BF16+FP32` Sweep & Dual-Annotator Human Audit (`1 ngày`)

### Step C1: Consolidated Full `445q` `BF16+FP32` Sweep on 3 Modal Accounts (`~4 – 6 giờ` wall-clock, `~$30 – $45`)
Run **once** with seed-invariant `BF16+FP32` code across all `445` frozen questions (`CoverageQA 145` + `in_105_core`, `PopQA 200`, `INFINITY-CHAT100 100`, `K=8`), and **explicitly report both Full `445q` AND the unseen held-out `non-fm4_30` split**:
- **Account 1 (`tdphuc-work`, `~4–5h`, `~$11–$13`):** `Dream-7B` Base/Inst (`entropy`, `origin`, `tpp`, `egi`, `daedal`, `explicit_ltr` at `T=L` & `T=L/2`, `semi_ar_b32`, `(ON, ON)`, **Our Method**) + `Qwen2.5-7B` Base/Inst (`T=0.6, 0.8, 1.0`, `open_fewshot`).
- **Account 2 (`no1ceboy`, `~5–6h`, `~$13–$15`):** `LLaDA-8B` Base/Inst (`entropy`, `origin`, `tpp`, `egi`, `daedal`, `explicit_ltr` at `T=L` & `T=L/2`, `semi_ar_b32`, `(ON, ON)`, **Our Method**) + `Llama-3.1-8B` Base/Inst (`T=0.6, 0.8, 1.0`, `open_fewshot`).
- **Account 3 (`phuclk30`, `~3–4h`, `~$8–$10`):** External baseline (`ReMDM-cap`), Method Ablations (`100q` `InfChat` + `145q` `CovQA`), and Unified `evaluate_run.py --compute-ppl --precision bf16` (`Mistral-7B-v0.3` + `BAAI/bge-m3` + `WS-1` `ValidPair` & common-support metrics).
- *(Note: Every account stays comfortably within its `$30` monthly free credit ceiling — total `Billed Cost = $0.00`!)*

### Step C2: Dual-Annotator Human Audit — Response-Level AND Set-Level (`n = 120 – 150` stratified responses + $K=8$ sets)
Replaces temporary rule-based checks to meet ACL 2027 rigor on homogenization:
- Export blinded CSV (`scripts/export_human_audit.py`) sampling `n = 150` individual responses AND matched $K=8$ prompt sets across key regimes (`entropy`, `Semi-AR B=32`, `DAEDAL`, `(ON, ON)`, `Our Method`) × `2` dLLMs on `INFINITY-CHAT100`.
- Two independent annotators score:
  1. **Response-Level Outcome Class:** `{Substantive, Truncated Stub, Spurious Refusal, Degenerate Repetition / Junk}`
  2. **Response-Level Coherence / Fluency (1–5 Likert)** (validates correlation vs `Mistral-7B-v0.3` `Prompt-Macro GeoPPL`)
  3. **Set-Level Semantic Idea Diversity (1–5 Likert + distinct-idea count across $K=8$ responses):** Verifies whether distinct clusters represent genuinely distinct ideas/perspectives rather than surface paraphrases or repetitive padding.
- Compute **Krippendorff's $\alpha$** (target $\alpha \ge 0.70$) + confusion matrix vs automated `classify_sample_validity` and Spearman correlation vs `Mistral-7B-v0.3` NLL & `ValidPair Diversity`.

---

## 5. Detailed Plan: Phase D — ACL 2027 Paper Drafting & Reproducibility Release (`2 – 3 ngày`)

### Proposed ACL 2027 Special Theme Paper Outline (8 Pages + Appendix)
1. **Section 1 — Introduction:** *Beyond Premature Termination*: framing Failure Transmutation (*Premature Truncation ↔ Forced-Length Repetition ↔ Valid Diversity Collapse*) within the ACL 2027 Special Theme and positioning directly against 2026 length-control (*Rainbow Padding, DAEDAL, Survival-Guided, LR-DLLM*) and sampler-bias (*Flexibility Trap, LCR/EGI, Who Gets Unmasked?, Sampler Correctness*) works.
2. **Section 2 — Experimental Setup & Neutral Evaluation Protocol:** Twin pairs (`Dream/Qwen2.5`, `LLaDA/Llama-3.1`), `445q` frozen suite (`fm4_30` dev vs unseen held-out split), `ValidPair Diversity (Clean)`, common-support `ValidVS m=4`, diagnostic `Prompt-Macro GeoPPL` (`Mistral-7B-v0.3`), Holm-Bonferroni & DiD stats.
3. **Section 3 — Diagnosing Decoding-Induced Homogenization & Failure Transmutation:**
   - *3.1 H1 vs H2 Disentanglement & Twin Controls (Table 1):* Raw `entropy` truncation (`H1`), persistent `H2` in `Semi-AR B=32` and `(ON, OFF)` vs `(ON, ON)`, and `2×2` factorial anatomy.
   - *3.2 Why 2026 Fixes Fail Under Distributional Lenses (Table 2):* `TPP`, `EGI`, faithful `DAEDAL`, `Fixed (ON, ON)`, and `Explicit LTR` at `T=L` vs parallel `T=L/2` breakdown.
   - *3.3 Mechanistic Probes:* Same-position 3-branch EOS intervention (`+66.8 pp` spillover `A - C`, Figure 2) + noise-timing control (`high_to_low` > `low_to_high` >> `first_step` with $\widetilde{H}_\pi$).
   - *3.4 Negative Controls:* `PopQA Full 200q` (`R-THR ≈ 1.0`, no evidence of substantial asymmetric tail collapse under corrected `BF16` settings) + forensic note on `fp16` `entropy` `NaN`.
4. **Section 4 — Training-Free Iso-NFE Commitment Controller (Phase B Method):** Formal formulation grounded in Phase A.5+ mechanisms at both `T=L` and `T=L/2`.
5. **Section 5 — Main Results, Held-Out `445q` Evaluation, Ablations & Set-Level Human Audit.**
6. **Section 6 — Related Work, Limitations & Ethics Statement.**

### Reproducibility & Release Checklist (Before Submission)
- [ ] `requirements.txt` + exact Hugging Face model commit SHAs pinned in `configs/r6_protocol.yaml`.
- [ ] Zero hardcoded local paths (`grep "/home/tuantb"` returns 0).
- [ ] `scripts/prepare_datasets.py` reproduces `data/frozen/manifest.json` SHA-256 checksums.
- [ ] `pytest -q` passes 100% including 8/8 numerical validity checks and resume seed invariance.
- [ ] All summary evaluation JSONs, figure generation scripts, and blinded human-audit protocol committed cleanly to git.
