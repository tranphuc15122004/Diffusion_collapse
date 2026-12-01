# Phase A.5 (Numerical Validity & Scientific Revalidation) Implementation & Execution Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate every numerical, measurement, statistical, and reproducibility defect uncovered by the Phase A audit (starting with Dream's `fp16` `entropy` `NaN` bug, LLaDA's LEM temperature mismatch, `GeoMean PPL` Jensen bias, missing DiD interaction tests, and resume seed mutation), then execute the Stage 1–3 native `BF16+FP32` revalidation suite (`A5-1`..`A5-5`) on Modal `A100-40GB` to lock `PROBLEM_SCOPE_V3.md` before Phase B.

**Architecture:** Clean, surgical fixes layered on the existing `diffusion_collapse` pipeline without breaking backward compatibility with legacy R5 / Phase A run directories: (1) enforce `float32` sampler arithmetic in `DreamTrajectoryLogger.logits_hook` and add an optional `explicit_ltr` diagnostic policy; (2) separate raw $T=1.0$ probabilities ($p^{\text{raw}}$) for trajectory/LEM diagnostics from sampling probabilities ($p^{\text{sample}}$) in `src/llada_sampler.py`, and replace hardcoded `[:6]` LEM slicing with true entity-span alignment; (3) upgrade `src/metrics/fluency.py`, `src/metrics/stats.py`, `scripts/evaluate_run.py`, and `scripts/analyze_phase_a.py` with corpus-level NLL-space `GeoMean PPL`, paired Difference-in-Differences (DiD) permutation tests, and 4-gram repetition / full-harmless refusal diagnostics; and (4) extend `scripts/modal_phase_a_bf16.py` with compact `phase_a5` suites so all revalidation runs finish in `~1–1.5h` wall-clock under `~$4–$7` free credit.

**Tech Stack:** Python 3.10–3.12, PyTorch 2.6+, HuggingFace `transformers`, `bitsandbytes` (T4 NF4), `BAAI/bge-m3`, `mistralai/Mistral-7B-v0.3`, `numpy`, `scipy`, `statsmodels` (optional for Stage 3 GLMM, or `scipy`/`sklearn` fallback), `pytest`, `PyYAML`, `modal`.

**Spec:** [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md) | [PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md) | [PHASE_A5_EXECUTION_RUNBOOK.md](PHASE_A5_EXECUTION_RUNBOOK.md) (Multi-Compute `T4` + `3× Modal` + `Colab CLI` Schedule) | [r6_protocol.yaml](../../configs/r6_protocol.yaml)

## Global Constraints
- Frozen seed `42` and frozen datasets in `data/frozen/` (`CoverageQA 145`, `PopQA 200`, `INFINITY-CHAT100 100`) MUST NOT be modified.
- All sampler probability & entropy arithmetic MUST execute in `float32` across `FP16`, `BF16`, and `FP32` model weights; zero `NaN`/`Inf` permitted in confidence vectors or `torch.multinomial` calls.
- All trajectory & LEM diagnostics MUST use raw unscaled probabilities $p^{\text{raw}} = \text{softmax}(z)$ (`temperature=1.0`, no `top_p`) identically for both `Dream-7B` and `LLaDA-8B`.
- Local `Tesla T4` VRAM ceiling: `<= 12.5 GB` (`--precision nf4` + `float32` sampler hook); Modal `A100-40GB` / `RTX 3090` VRAM ceiling: `<= 22.5 GB` (`--precision bf16`).
- Interrupted-run resumption in `scripts/run_benchmark.py` MUST produce bit-identical per-question seeds regardless of which subset of items was already completed.
- Do NOT write Phase B (`PA-AMR`) method code or launch Full `445q` runs until Gate 4 is explicitly signed off.

---

## File Structure Map

| File | Action | Single Responsibility |
| :--- | :---: | :--- |
| `src/trajectory_logger.py` | Modify | Return `logits.float()` in `logits_hook` so Dream's `sample_tokens` runs in `FP32` (fixing `fp16` `1e-10 -> 0` `NaN` and `alg_temp > 0` multinomial underflow); retain online memory cleanup |
| `src/model_loader.py` | Modify | Support `alg == "explicit_ltr"` diagnostic baseline for Dream (strict left-to-right parallel unmasking at any `steps`, matching A3 in Card A5-2) |
| `src/llada_sampler.py` | Modify | Compute and return `unmask_probs` from raw `T=1.0` softmax ($p^{\text{raw}}$) while sampling $x_0$ from $p^{\text{sample}}$ (`T, top_p`); use `torch.special.xlogy` for NaN-free negative entropy; add `alg == "explicit_ltr"` |
| `src/metrics/trajectory.py` | Modify | Add `extract_entity_token_span(gen_ids_row, active_len, tokenizer, dataset)` replacing blind `min(alen, 6)` LEM slicing |
| `src/metrics/fluency.py` | Modify | Add `summarize_corpus_ppl_from_nlls(per_question_nlls, n_boot, seed)` computing true `corpus_geomean_ppl = exp(mean(all_valid_nlls))` with NLL-space bootstrap CI |
| `src/metrics/stats.py` | Modify | Add `paired_did_permutation_test(base_a, var_a, base_b, var_b, n_perm, seed)` for Difference-in-Differences (`Delta_B - Delta_A`) and `two_group_diff_permutation_test` for PopQA Head-vs-Tail interaction |
| `scripts/run_benchmark.py` | Modify | Fix resume seed determinism (`seed` anchored to `orig_idx` in `all_items` / `item["id"]`); wire `extract_entity_token_span` into LEM loop; support `--alg explicit_ltr` |
| `scripts/evaluate_run.py` | Modify | Report true `corpus_geomean_ppl` (keeping legacy `question_mean_geomean_ppl` only as deprecated alias), `4gram_repeat_frac`, and full-harmless `spurious_refusal_rate` |
| `scripts/analyze_phase_a.py` | Modify | Add paired DiD contrasts (`Dream vs Qwen`, `LLaDA vs Llama-3.1`) and PopQA `Tail vs Head` interaction test + strict Card A2-1 / A5-1 gate verdicts |
| `scripts/modal_phase_a_bf16.py` | Modify | Add `phase_a5_stage1b` (`A2/A3`), `phase_a5_stage2_dream`, `phase_a5_stage2_llada` (`2×2` factorial + decoupled `(L, T)` Canvas), and `eval_bf16_all` remote evaluator |
| `tests/test_dream_hooks.py` | Modify | Add `"entropy"` and `alg_temp=1.0` tests; verify 0 NaNs across `FP16`/`BF16`/`FP32` and distribution-sensitive position ranking (8-item Numerical Validity Checklist) |
| `tests/test_phase_a5_revalidation.py` | Create | Unit tests for `p_raw` vs `p_sample` in LLaDA, `extract_entity_token_span`, `corpus_geomean_ppl` Jensen fix, `paired_did_permutation_test`, `explicit_ltr`, and resume seed invariance |
| `requirements.txt` | Create | Pinned dependency manifest matching verified Modal + local environments |
| `scripts/*.sh` (7 scripts) | Modify | Replace hardcoded `/home/tuantb/diffusion_collapse` with dynamic `ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"` |

---

## Stage 0: Numerical Integrity, Measurement & Reproducibility (Card A5-0 / Gate 1)

### Task 1: Fix Dream `fp16` `entropy` `NaN` & Enforce 8-Item Numerical Validity Tests

**Files:**
- Modify: `src/trajectory_logger.py:47-77`
- Modify: `src/model_loader.py:70-133`
- Modify: `tests/test_dream_hooks.py:45-117`

**Interfaces:**
- Produces:
  - `DreamTrajectoryLogger.logits_hook(step, x, logits) -> torch.Tensor` returning **`logits.float()`** (always `torch.float32`), while preserving online `float32` `probs = F.softmax(gen_logits.float(), dim=-1)` logging and `eos_suppress_frac`.
  - `generate_dream_batch(..., alg="explicit_ltr", ...)` (or dedicated helper `generate_dream_explicit_ltr_batch`) that unmasks strictly left-to-right `number_transfer_tokens` per step using Dream forward passes + `logits.float()`, returning the exact same dict schema as `generate_dream_batch`.

- [ ] **Step 1: Write failing unit tests in `tests/test_dream_hooks.py` covering the 8-item Numerical Validity Checklist**
  - Parametrize `test_dream_online_hooks_and_left_padding` over `["entropy", "maskgit_plus", "topk_margin", "origin"]`.
  - Add `test_dream_entropy_fp16_no_nan_and_distribution_sensitive`:
    1. Construct synthetic `float16` logits (`vocab=256`, `top_p=0.95`, `temperature=0.6`) passed through `DreamTrajectoryLogger.logits_hook` into Dream's `sample_tokens(..., neg_entropy=True)` and assert `torch.all(torch.isfinite(confidence))` (0 NaNs in `fp16`, `bf16`, `fp32`).
    2. Construct two batches where position `j=8` has peaky low-entropy logits (`[10.0, 0, 0, ...]`) and position `j=0` has uniform high-entropy logits (`[0, 0, ...]`) — assert `diffusion_generate(..., alg="entropy")` unmasks `j=8` at `step == 1` (proving ranking depends on logit distribution, NOT fixed index order!).
    3. Run `diffusion_generate(..., alg="entropy", alg_temp=1.0)` on `float16` `tiny_dream` and assert zero `CUDA`/CPU `multinomial` errors, finite `unmask_probs`, and no committed position re-selected.
- [ ] **Step 2: Run `pytest tests/test_dream_hooks.py -v` and confirm FAIL (`NaN` in `fp16` entropy / `multinomial` failure).**
- [ ] **Step 3: Update `src/trajectory_logger.py:76` to `return logits.float()` (casting only after in-place EOS suppression, ensuring `self._step_probs_cache` is still released in `tokens_hook`), and add `alg == "explicit_ltr"` support in `src/model_loader.py`.**
- [ ] **Step 4: Run `pytest tests/test_dream_hooks.py -v` and confirm PASS.**
- [ ] **Step 5: Run T4 R2 VRAM smoke check (`--model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 --alg entropy --split smoke10 --max-items 2`) and confirm `peak_vram_gb <= 12.5` and `rho_ltr < 0.99` (NOT `1.000`).**

---

### Task 2: Standardize LLaDA/Dream LEM (`p_raw` + Entity Span) & Fix Resume Seed Mutation

**Files:**
- Modify: `src/llada_sampler.py:37-69, 144-194`
- Modify: `src/metrics/trajectory.py:163-201`
- Modify: `scripts/run_benchmark.py:134-205, 274-300`
- Create: `tests/test_phase_a5_revalidation.py`

**Interfaces:**
- Produces:
  - `src/llada_sampler.py`:
    - `_sample_block_predictions(logits_3d, temperature, top_p)` returns `(x0, chosen_raw_probs, chosen_sample_probs, margin, neg_entropy, tok_entropy_bits)` where `chosen_raw_probs = gather(F.softmax(logits_f, dim=-1), x0)` (`T=1.0`, no `top_p`) and `neg_entropy = torch.special.xlogy(probs_sample, probs_sample).sum(dim=-1)`.
    - `generate_llada_batch` uses `chosen_sample_probs` for `maskgit_plus` confidence ranking, records **`chosen_raw_probs`** into `unmask_probs` (matching `DreamTrajectoryLogger` and `compute_leave_entity_masked_prob` at `T=1.0`!), and supports `alg == "explicit_ltr"`.
  - `src/metrics/trajectory.py`:
    - `extract_entity_token_span(gen_ids_row: Sequence[int], active_len: int, tokenizer: Any, dataset: str = "popqa_stratified") -> tuple[int, int]` — locates the token slice corresponding to the cleaned answer entity (skipping leading whitespace, newlines, `"Answer:"`, or boilerplate lead-ins like `"The capital of ... is"` if present, bounded to `[0, active_len)`).
  - `scripts/run_benchmark.py`:
    - `compute_item_seed(base_seed: int, item_id: str, chunk_idx: int) -> int` — deterministic across any resumption subset (e.g., using `orig_idx` from `all_items` or `zlib.crc32(item_id.encode()) % 100000` so resuming after interruption yields the exact same seed for every remaining question!).

- [ ] **Step 1: Write failing unit tests in `tests/test_phase_a5_revalidation.py`:**
  - `test_llada_unmask_probs_match_raw_softmax_zero_drift_on_static_model`: with a constant-logit mock LLaDA model (`temperature=0.6, top_p=0.95`), verify `p_lem_final - p_unmask == 0.0` (within `1e-5`) instead of `-0.206`!
  - `test_extract_entity_token_span_skips_boilerplate_and_handles_short_answers`: test `"Answer: Ungheni\nQuestion: ..."` -> isolates `"Ungheni"`, and `"Qasr-e Shirin"` -> isolates full 4-token span (not arbitrary 6-token slice including trailing newline/boilerplate).
  - `test_resume_seed_invariance`: verify `compute_item_seed` returns identical seeds for item #5 whether running from scratch (`all_items[0..9]`) or resuming after `all_items[0..4]` are already in `completed_ids`.
- [ ] **Step 2: Run `pytest tests/test_phase_a5_revalidation.py -v` and confirm FAIL.**
- [ ] **Step 3: Implement updates in `src/llada_sampler.py`, `src/metrics/trajectory.py`, and `scripts/run_benchmark.py`.**
- [ ] **Step 4: Run `pytest tests/test_phase_a5_revalidation.py tests/test_phase_a_upgrades.py -v` and confirm PASS.**

---

### Task 3: Fix `Corpus GeoMean PPL`, Add Paired DiD & PopQA Interaction Tests, Full-Harmless Refusal & 4-Gram Repeat

**Files:**
- Modify: `src/metrics/fluency.py:17-38`
- Modify: `src/metrics/stats.py:36-121`
- Modify: `scripts/evaluate_run.py:181-273`
- Modify: `scripts/analyze_phase_a.py:33-197`
- Test: `tests/test_phase_a5_revalidation.py`

**Interfaces:**
- Produces:
  - `src/metrics/fluency.py`:
    - `summarize_corpus_ppl_from_nlls(per_question_mean_nlls: Sequence[float], n_boot: int = 10000, seed: int = 42) -> dict[str, float]` — bootstraps `mean_nll` across questions, then transforms `{mean, ci_low, ci_high}` via `math.exp(min(v, 20.0))` so `corpus_geomean_ppl == exp(mean(question_nlls))` (eliminating Jensen's inequality upward bias!).
  - `src/metrics/stats.py`:
    - `paired_did_permutation_test(base_a, var_a, base_b, var_b, n_perm=10000, seed=42) -> dict[str, float]` — runs paired sign-flip permutation test on `(var_b - base_b) - (var_a - base_a)` across shared question IDs, returning `{did_mean, did_ci_low, did_ci_high, delta_a_mean, delta_b_mean, p_value, n}`.
    - `unpaired_diff_permutation_test(group_a, group_b, n_perm=10000, seed=42) -> dict[str, float]` — tests `mean(group_b) - mean(group_a)` for PopQA `Delta_Tail` vs `Delta_Head` (where Head and Tail are distinct question strata, $n=100$ each).
  - `scripts/evaluate_run.py`:
    - Adds `corpus_geomean_ppl` (primary), `question_geomean_ppl_legacy` (for side-by-side audit comparison), and `fourgram_repeat_frac` directly to the `infinity_chat` section of every run report.
  - `scripts/analyze_phase_a.py`:
    - Computes paired DiD contrasts (`Dream vs Qwen` and `LLaDA vs Llama-3.1` on `CovQA NormRecall@8` and `InfChat VS_0.5`), PopQA `Tail vs Head` absolute interaction test + `R-THR` strict Card A2-1 gate (`CI_high < 0.85`), and Holm-Bonferroni adjustment per contrast family.

- [ ] **Step 1: Write failing unit tests in `tests/test_phase_a5_revalidation.py`:**
  - `test_corpus_geomean_ppl_eliminates_jensen_outlier_bias`: on question NLLs `[2.0, 2.0, 2.0, 2.0, 10.0]`, verify `corpus_geomean_ppl["mean"] == math.exp(3.6) ≈ 36.6` instead of arithmetic mean of per-question PPLs (`≈ 4411.2`).
  - `test_paired_did_permutation_test_detects_differential_drop`: verify `p < 0.01` when `delta_b = -0.30` and `delta_a = -0.02`, and `p > 0.20` when both drop identically.
  - `test_unpaired_diff_permutation_test_tail_vs_head`: verify significant p-value when Tail drops `-0.20` vs Head `-0.02`, and non-significant when both drop `-0.05`.
- [ ] **Step 2: Run `pytest tests/test_phase_a5_revalidation.py -v` and confirm FAIL.**
- [ ] **Step 3: Implement updates in `src/metrics/fluency.py`, `src/metrics/stats.py`, `scripts/evaluate_run.py`, and `scripts/analyze_phase_a.py`.**
- [ ] **Step 4: Run `pytest -q` and confirm ALL unit tests pass (legacy + Phase A + Phase A.5).**

---

### Task 4: Reproducibility Cleanup (Portable Paths, Dependency Manifest & Frozen Data Checksums)

**Files:**
- Create: `requirements.txt`
- Modify: `scripts/run_r4_smoke.sh`, `scripts/run_r5_pilot.sh`, `scripts/run_wave_a0_smoke.sh`, `scripts/run_wave_a1_t4.sh`, `scripts/run_wave_a2_fm3.sh`, `scripts/run_r6_full_3090.sh`, `scripts/run_deep_probes_t4.sh`, `scripts/run_deep_probes_p34_llada.sh`, `scripts/run_phase_a_t4_master.sh`, `scripts/run_in_tmux.sh`
- Modify: `README.md` (add reproduction & `data/frozen/manifest.json` verification section)

- [ ] **Step 1: Create pinned `requirements.txt`** matching the verified package versions from `scripts/modal_phase_a_bf16.py` (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `pyyaml`, `scipy`, `scikit-learn`, `numpy`, `huggingface_hub`, `einops`, `matplotlib`, `sentencepiece`, `protobuf`, `safetensors`, `pytest`).
- [ ] **Step 2: Replace every hardcoded `/home/tuantb/diffusion_collapse` in `scripts/*.sh`** with:
  ```bash
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  WORKDIR="$(dirname "$SCRIPT_DIR")"
  ```
- [ ] **Step 3: Run `grep -rn "/home/tuantb" scripts/ src/ configs/ tests/` and confirm 0 matches.**
- [ ] **Step 4: Document `scripts/prepare_datasets.py` + `data/frozen/manifest.json` SHA-256 verification and model commit hashes in `README.md`.**
- [ ] **Step 5: Commit Stage 0 changes cleanly and verify `pytest -q` is 100% GREEN (Gate 1 passed!).**

---

## Stage 1–3: Native `BF16+FP32` Revalidation Execution Runbook (Modal `A100-40GB`)

### Task 5: Stage 1A — Finalize Unified `BF16` Evaluation on All 35 Downloaded Runs with Fixed `Corpus GeoMean PPL` & DiD (Card A5-1)

**Status Update (2026-12-01):** All `35/35` native `BF16` runs (`acc1_dream_qwen` + `acc2_llada_llama` + `acc3_fm3_popqa_full`) are **already downloaded** and merged into `results/phase_a_bf16/all_runs/` (`40` folders including `fm4_*` & `*_popqa_s16` slices). Preliminary CPU diagnostics & DiD tests ALREADY locked **Unified Scenario B** and **dropped FM-3** (`PopQA Full`: Dream `R-THR=0.990`, LLaDA `R-THR=1.092`).

**Files:**
- Modify: `scripts/modal_phase_a_bf16.py` (ensure `evaluate_run.py` remote command uses updated `Corpus GeoMean PPL` & `4gram_repeat_frac`)

- [x] **Step 1: Verify `35/35` run completeness in `results/phase_a_bf16/all_runs/` (DONE).**
- [ ] **Step 2: Run/re-run unified `evaluate_run.py --compute-ppl --precision bf16` (`Mistral-7B-v0.3 bf16` + `BAAI/bge-m3`) on Modal `no1ceboy` (`A100-40GB`, `~15–20 min`, `~$0.8–$1.0`) using Stage 0's fixed `Corpus GeoMean PPL` & `4gram_repeat_frac`.**
  - Download `results/phase_a_bf16/phase_a_bf16_eval.json`.
- [ ] **Step 3: Run updated `scripts/analyze_phase_a.py` locally on CPU** to produce `results/phase_a_bf16/phase_a5_bf16_stats.json` and `PHASE_A5_BF16_READOUT.md` containing full `VS_0.5`, `Corpus GeoMean PPL`, `TruncRate`, `4-gram Repeat%`, `Distinct-2`, and paired DiD permutation tests.
- [x] **Step 4: Gate 2A Verdict Locked — Unified Scenario B (`Dream` & `LLaDA` both collapse under ALL deterministic confidence/entropy samplers; FM-3 dropped).**

---

### Task 6: Stage 1B & Stage 2 — Add `phase_a5` Suites to Modal Orchestrator & Execute Disentanglement, Symmetric 2×2 Factorial, and Decoupled Canvas `(L, T)` (Cards A5-2, A5-3, A5-4; `A5-5` Dropped)

**Files:**
- Modify: `scripts/modal_phase_a_bf16.py` (or create `scripts/modal_phase_a5_bf16.py` reusing the cached Modal volume `diffusion-collapse-bf16`!)

- [ ] **Step 1: Add compact, resumable Phase A.5 suites (total `~1.5–1.8 GPU-h` across 3 accounts, `~45–60 min` wall-clock, `~$3.5–$4.5`):**
  - **Suite `a5_stage1b_disentangle` (`tdphuc-work`, `~20 min`, `~$0.8`):**
    1. `a2_dream_inst_bf16_fp32_entropy` (`fm4_30`, `30q`, `K=8`, `alg=entropy` with Stage 0 `logits.float()`) — confirms `BF16+FP32` vs raw `BF16` (`acc1`).
    2. `a3_dream_inst_bf16_explicit_ltr_s64` (`fm4_30`, `30q`, `K=8`, `alg=explicit_ltr`) & `a3_dream_inst_bf16_explicit_ltr_popqa_s16` (`popqa_stratified`, `fm4_30` or `pilot 40q`, `T=16`) — confirms legacy `fp16` LTR artifact directly.
    - *(Run `a1_dream_inst_nf4_fp32_entropy` on local **Tesla T4** in parallel, `~15 min`, `$0`, to isolate 4-bit quantization vs FP32 sampler arithmetic!)*
  - **Suite `a5_stage2_factorial_dream` (`phuclk30`, `~30–35 min`, `~$1.4`):**
    1. **Symmetric 2×2 Factorial missing cells on `Dream-Inst` (`fm4_30` CovQA+InfChat `20q`, `K=8`) — covers BOTH `entropy` AND `maskgit_plus`:**
       - `fact_dream_entropy_eos35_algtemp00` (`alg=entropy, eos_suppress_frac=0.35, alg_temp=0.0`)
       - `fact_dream_entropy_eos35_algtemp10` (`alg=entropy, eos_suppress_frac=0.35, alg_temp=1.0`) — **`(ON, ON)` cell for `Dream entropy`!**
       - `fact_dream_maskgit_eos00_algtemp10` (`alg=maskgit_plus, eos_suppress_frac=0.0, alg_temp=1.0`)
       - `fact_dream_maskgit_eos35_algtemp10` (`alg=maskgit_plus, eos_suppress_frac=0.35, alg_temp=1.0`) — **`(ON, ON)` cell for `Dream maskgit+`!**
    2. **Decoupled Canvas `(L, T)` on `Dream-Inst entropy` (identical `n=15` InfChat prompts, `K=8`):**
       - Fixed $T=64$: `L ∈ {64, 128, 256}`
       - Matched $L=T$: `L ∈ {32, 64, 128, 256}` (reusing `L=64` across both sweeps!)
  - **Suite `a5_stage2_factorial_llada` (`no1ceboy`, `~30–35 min`, `~$1.5`):**
    1. **Symmetric 2×2 Factorial missing cells on `LLaDA-Inst` (`fm4_30` CovQA+InfChat `20q`, `K=8`) — covers BOTH `entropy` AND `maskgit_plus`:**
       - `fact_llada_entropy_eos35_algtemp10` (`alg=entropy, eos_suppress_frac=0.35, alg_temp=1.0`) — **`(ON, ON)` cell for `LLaDA entropy`!**
       - `fact_llada_maskgit_eos35_algtemp00`, `fact_llada_maskgit_eos00_algtemp10`, `fact_llada_maskgit_eos35_algtemp10`
    2. **Decoupled Canvas `(L, T)` on `LLaDA-Inst entropy` (identical `n=15` InfChat prompts, `K=8`):**
       - Fixed $T=64$: `L ∈ {64, 128, 256}`
       - Matched $L=T$: `L ∈ {32, 64, 128, 256}`
  - ~~Conditional Suite `a5_stage3_fm3_probe`~~ — **DROPPED AT GATE 2A** (`PopQA Full BF16` already refuted FM-3 on both dLLMs; saves `~$1.4` and keeps scope sharp).
- [ ] **Step 2: Launch `a5_stage1b_disentangle`, `a5_stage2_factorial_dream`, and `a5_stage2_factorial_llada` in parallel across the 3 Modal accounts** (all well under `$30` free credit; `Billed Cost = $0.00`).
- [ ] **Step 3: Download results to `results/phase_a5/` and run unified `evaluate_run.py --compute-ppl --precision bf16` (`~10–15 min`).**

---

### Task 7: Gate 4 — Final Revalidation Synthesis & `PROBLEM_SCOPE_V3.md` Freeze

**Files:**
- Create: `docs/PHASE_A5_REVALIDATION_REPORT.md`
- Create: `docs/PROBLEM_SCOPE_V3.md`

- [ ] **Step 1: Run consolidated statistical & diagnostic analysis** (`results/phase_a5/phase_a5_final_stats.json`) covering:
  - `BF16` Twin-Control DiD table (`Dream/Qwen` + `LLaDA/Llama-3.1`) demonstrating that deterministic dLLMs collapse below AR on `Substantive` & `CovQA` while stochastic unmasking unlocks coverage/diversity.
  - `A0 vs A1 vs A2 vs A3` disentanglement table cleanly attributing the legacy `fp16` `NaN` LTR artifact.
  - Full **Symmetric 2×2 Factorial** table (`TruncRate`, `4-gram Repeat%`, `Distinct-2`, `VS_0.5`, `Corpus GeoMean PPL`, `CovQA NormRecall@8`) across BOTH `Dream-Inst` and `LLaDA-Inst` (`entropy` & `maskgit+`), comparing `(ON, ON)` vs `Semi-AR B=32`.
  - Decoupled Canvas `(L, T)` table on identical `n=15` prompts (`TruncRate` & `ActLen`).
  - Concise **FM-3 Negative Control** table (`PopQA Full 200q BF16`: Dream `R-THR=0.990`, LLaDA `R-THR=1.092`).
- [ ] **Step 2: Draft `docs/PHASE_A5_REVALIDATION_REPORT.md` and `docs/PROBLEM_SCOPE_V3.md`** locking:
  - **Unified Paper Thesis:** *Universal Post-Training × Greedy-Commitment Collapse in Discrete Diffusion LLMs (`Early EOS Backward Flood` $\leftrightarrow$ `Secondary Repetition Trap` $\perp$ `Position Stochasticity`)* across both AR-initialized (`Dream-7B`) and from-scratch (`LLaDA-8B`) dLLMs.
  - Exact Phase B empirical target (must strictly beat static samplers, `Semi-AR B=32`, AND naive `(ON, ON)` under iso-NFE) + final **Full `445q` `BF16`** & **Dual-Annotator Human Audit (`n=120–150`, Krippendorff's $\alpha$)** roadmap.
- [ ] **Step 3: Present Gate 4 report for human partner approval before starting Phase B.**

---

## Verification & Promotion Summary

| Gate | Verification Command | Promotion Criterion |
| :--- | :--- | :--- |
| **Gate 1 (Stage 0)** | `pytest -q` + T4 `smoke10` VRAM check + `grep "/home/tuantb"` | 8/8 numerical checks PASS, 0 NaNs in `fp16`/`bf16`/`fp32` `entropy` & `alg_temp > 0`, `p_raw` LEM drift = 0 on static model, resume seed invariant, T4 VRAM `<= 12.5 GB`, 0 hardcoded paths |
| **Gate 2 (Stage 1)** | `python3 scripts/analyze_phase_a.py --bf16-all` | All 35 `BF16` runs evaluated with `Corpus GeoMean PPL` + DiD tests; `A1/A2/A3` disentangled; Dream classified cleanly into Scenario B vs C |
| **Gate 3 (Stage 2–3)** | `python3 scripts/analyze_phase_a.py --phase-a5-causal` | `2×2` Factorial `(ON, ON)` completed on Dream & LLaDA; Decoupled Canvas `(L, T)` completed on identical prompts; FM-3 formally Kept or Dropped |
| **Gate 4 (Scope Freeze)** | Human review of `docs/PROBLEM_SCOPE_V3.md` | Surviving diagnostic story & Phase B target locked; **unlocks Phase B** |
