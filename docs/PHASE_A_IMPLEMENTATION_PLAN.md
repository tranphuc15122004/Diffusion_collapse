# Phase A (Paper-Ready Diagnostic Analysis) Implementation & Execution Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the `diffusion_collapse` codebase to support dual-architecture white-box diagnostics (`Dream-7B` + `LLaDA-8B`, `Qwen2.5-7B` + `Llama-3.1-8B`), `Semi-AR Block (B=32)`, dual precision (`T4 nf4` + `RTX 3090 bf16`), and unbiased neutral evaluation (`Mistral-7B-v0.3` GeoMean PPL), then execute Wave A0–A2 diagnostic runs to lock the paper's Problem Scope and Analysis before Phase B (`PA-AMR`).

**Architecture:** Clean modular separation: (1) a self-contained white-box `LLaDA-8B` reverse-diffusion sampler (`src/llada_sampler.py`) mirroring `DreamTrajectoryLogger` outputs with zero retained logit tensors; (2) an iso-NFE `Semi-AR Block (B=32)` wrapper for `Dream-7B` in `src/model_loader.py`; (3) architecture-agnostic metric modules (`src/metrics/`) parameterized by `stop_token_ids` and `shift_logits` plus unbiased `Mistral-7B-v0.3` NLL/GeoMean PPL and Holm-Bonferroni stats; and (4) resumable CLI runners/shell scripts that execute identically on T4 (`--precision nf4`) and RTX 3090 (`--precision bf16`).

**Tech Stack:** Python 3.10+, PyTorch, HuggingFace `transformers`, `bitsandbytes` (for T4 NF4), `sentence-transformers` (`BAAI/bge-m3`), `numpy`, `scipy`, `pytest`, `PyYAML`.

**Spec:** [PROBLEM_SCOPE_V2.md](file:///home/tuantb/diffusion_collapse/docs/PROBLEM_SCOPE_V2.md) | [r6_protocol.yaml](file:///home/tuantb/diffusion_collapse/configs/r6_protocol.yaml) | [PHASE_A_EXPERIMENT_CARDS.md](file:///home/tuantb/diffusion_collapse/docs/PHASE_A_EXPERIMENT_CARDS.md)

## Global Constraints
- Frozen random seed `seed: 42`; frozen datasets in `data/frozen/` (`CoverageQA 145`, `PopQA 200`, `INFINITY-CHAT100 100`) MUST NOT be modified.
- T4 VRAM ceiling: `<= 12.5 GB` (`--precision nf4`, `batch_size_qa=8`, `batch_size_open=4`); RTX 3090 VRAM ceiling: `<= 22.5 GB` (`--precision bf16`, `batch_size_qa=4`, `batch_size_open=2`).
- Never retain full `[B, L, V]` logit tensors across denoising steps; extract step entropy and chosen-token probabilities online in `float32` and release references each step.
- Exact architecture token metadata verified from local HF cache:
  - `Dream-7B`: `mask_token_id=151666`, `stop_token_ids=(151643, 151645)`, `shift_logits=True`, `lem_attention_mask="full"`.
  - `LLaDA-8B`: `mask_token_id=126336`, `stop_token_ids=(126081, 126348)`, `shift_logits=False`, `lem_attention_mask="none"` (pass `attention_mask=None` to `LLaDAModelLM.forward`).
- All benchmark runs MUST be atomically resumable per question ID via `predictions.jsonl` + `trajectories/<id>.npz`.
- Backward compatibility: all existing tests (`tests/test_dream_hooks.py`, `tests/test_metrics.py`) MUST remain green, and `scripts/evaluate_run.py` MUST still read legacy R5 run directories cleanly.

---

## File Structure Map

| File | Action | Single Responsibility |
| :--- | :---: | :--- |
| `configs/r6_protocol.yaml` | Created | Frozen Phase A / R6 protocol with `t4_nf4` & `rtx3090_bf16` profiles, 8-model registry, `Mistral-7B-v0.3` PPL config |
| `src/data_utils.py` | Modify | Support loading `r6_protocol.yaml` and helper `resolve_model_spec(model_id, proto)` |
| `src/model_loader.py` | Modify | Dual precision (`nf4` vs `bf16`), `llada` loading (`AutoModel` + `trust_remote_code=True`), `generate_dream_semi_ar_batch` (iso-NFE `B=32`) |
| `src/llada_sampler.py` | Create | White-box reverse diffusion sampler for `LLaDA-8B` supporting `origin`, `entropy`, `maskgit_plus`, `topk_margin`, and `semi_ar_b32` with identical return schema to `generate_dream_batch` |
| `src/metrics/knowledge.py` | Modify | Add `normalized_recall` (`|matched|/min(K,|G|)`) to `compute_coverageqa_metrics` |
| `src/metrics/trajectory.py` | Modify | Dynamic `stop_token_ids` & `lem_attention_mask` (`"full"` vs `"none"`), plus `compute_early_eos_flood_metrics(...)` |
| `src/metrics/diversity.py` | Modify | Add `compute_distinct_n(texts, n=2)` repetition guardrail |
| `src/metrics/fluency.py` | Modify | Support `--precision nf4|bf16`, return per-text `nll` alongside `ppl` so callers compute `geomean_ppl`, `median_ppl`, `mean_nll`, `mean_ppl` |
| `src/metrics/stats.py` | Modify | Add `holm_bonferroni(p_values)` and `bootstrap_ratio_ci(...)` for `R-THR_align` / `R-THR_step` |
| `scripts/run_benchmark.py` | Modify | Add `--protocol`, `--arch {dream,llada,ar}`, `--precision {nf4,bf16}`, `--temperature`, `--block-length`, model-aware `stop_token_ids` & LEM dispatch |
| `scripts/evaluate_run.py` | Modify | Evaluate new Tier-1/Tier-2 metrics (`normalized_recall`, `in_105_core`, `geomean_ppl`, `median_ppl`, `trunc_rate`, `distinct_2`, `early_eos_rate`), model-aware `stop_token_ids`, `--ppl-model` / `--precision` |
| `scripts/analyze_phase_a.py` | Create | Paired permutation + Holm-Bonferroni + `R-THR` + Pareto table generator producing `PHASE_A_R5_DECISION_MEMO.md` and `phase_a_stats.json` |
| `tests/test_phase_a_upgrades.py` | Create | Unit tests for all new metrics, `holm_bonferroni`, `llada_sampler` (with tiny mock model), `dream_semi_ar` stitching, and LEM `attention_mask` handling |
| `scripts/run_wave_a0_smoke.sh` | Create | R1–R4 verification gate (`pytest` + `smoke10` on `LLaDA-8B`, `Llama-3.1-8B`, `Dream semi_ar_b32`, `Mistral-7B-v0.3` PPL) |
| `scripts/run_wave_a1_t4.sh` | Create | Wave A1.1 (Dream/Qwen confounder fixes) + Wave A1.2 (`LLaDA-8B` vs `Llama-3.1-8B` contingency gate) on T4 |
| `scripts/run_wave_a2_fm3.sh` | Create | Wave A2.1 (`PopQA Full 200q`, `T in {64,32,16}` + LEM on `Dream-Inst` & `LLaDA-Inst`), accepts `PRECISION=nf4|bf16` |
| `scripts/run_r6_full_3090.sh` | Create | Portable Wave A2.2–A2.4 script (`--precision bf16`, RTX 3090 batch sizes, resumable) |

---

## Wave A0: Engineering Upgrade & R1–R4 Verification Tasks

### Task 1: Protocol Resolver & Dual-Precision Model Loader (`nf4` / `bf16`)

**Files:**
- Modify: `src/data_utils.py:14-20`
- Modify: `src/model_loader.py:14-62`
- Test: `tests/test_phase_a_upgrades.py`

**Interfaces:**
- Consumes: `configs/r6_protocol.yaml`
- Produces:
  - `resolve_model_spec(model_id: str, protocol: dict[str, Any]) -> dict[str, Any]` returning `{arch, mask_token_id, stop_token_ids, shift_logits, lem_attention_mask}` (with safe defaults if model ID is passed directly).
  - `get_hardware_profile(protocol: dict[str, Any], precision: str | None = None) -> dict[str, Any]`
  - `load_model_and_tokenizer(model_id: str, protocol: dict[str, Any], is_diffusion: bool, device_index: int = 0, precision: str | None = None) -> tuple[Any, Any]` — when `precision == "bf16"`, skips `BitsAndBytesConfig` and loads `torch_dtype=torch.bfloat16`; when `precision == "nf4"` (or `None` on legacy `r0_protocol.yaml`), uses 4-bit NF4 double quant + `fp16`. Note: for `LLaDA` (`arch == "llada"`), pass `trust_remote_code=True` and do NOT pass `attn_implementation="sdpa"` unless supported by `LLaDAConfig`.

- [ ] **Step 1: Write failing unit tests for protocol resolution & precision profile selection**
  Test `resolve_model_spec` for `Dream-v0-Instruct-7B`, `LLaDA-8B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and verify `get_hardware_profile(proto, "bf16")["quantization"]["load_in_4bit"] is False` while `"nf4"` returns `True`.
- [ ] **Step 2: Run `pytest tests/test_phase_a_upgrades.py -v` and confirm FAIL (`ImportError`).**
- [ ] **Step 3: Implement `resolve_model_spec` in `src/data_utils.py` and `get_hardware_profile` + `precision` branch in `src/model_loader.py`.**
- [ ] **Step 4: Run `pytest tests/test_phase_a_upgrades.py tests/test_dream_hooks.py tests/test_metrics.py -v` and confirm PASS.**

---

### Task 2: Tier-1 & Tier-2 Metric Upgrades (`Norm Recall@K`, `Early EOS`, `Distinct-2`, `Holm-Bonferroni`, Arch-Agnostic LEM)

**Files:**
- Modify: `src/metrics/knowledge.py:80-122`
- Modify: `src/metrics/trajectory.py:12-42, 123-155`
- Modify: `src/metrics/diversity.py`
- Modify: `src/metrics/stats.py`
- Test: `tests/test_phase_a_upgrades.py`

**Interfaces:**
- Produces:
  - `compute_coverageqa_metrics(...)`: adds `"normalized_recall": float(n_valid / min(len(predictions), len(answer_groups)))` (or `0.0` if `predictions` empty).
  - `compute_early_eos_flood_metrics(gen_ids: np.ndarray, unmask_steps: np.ndarray, total_steps: int, stop_token_ids: Sequence[int], early_frac: float = 0.20, trunc_threshold: int = 16) -> dict[str, float]` returning `{early_eos_token_frac, early_prefix_eos_rate, trunc_rate, mean_active_tokens}`.
  - `compute_leave_entity_masked_prob(..., attention_mask_mode: str = "full")` — passes `attention_mask="full"` when `"full"` (Dream) and omits `attention_mask` (`attention_mask=None`) when `"none"` (LLaDA).
  - `compute_distinct_n(texts: Sequence[str], n: int = 2) -> float`
  - `holm_bonferroni(p_values: Sequence[float]) -> list[float]`

- [ ] **Step 1: Write failing unit tests covering:**
  - `normalized_recall`: `K=8, |G|=20, 4 matched` -> `recall=0.2, normalized_recall=0.5`; `K=8, |G|=3, 3 matched` -> `recall=1.0, normalized_recall=1.0`.
  - `compute_early_eos_flood_metrics`: synthetic EOS-flood trajectory (`<|eot_id|>=126348` unmasked at steps `1..10` for `T=128` at positions `10..127`) -> `early_eos_token_frac > 0.5`, `early_prefix_eos_rate == 1.0`, `trunc_rate == 1.0`.
  - `compute_leave_entity_masked_prob` with a mock LLaDA model that asserts `attention_mask is None` and `shift_logits=False` aligns index `start:end` without shifting.
  - `compute_distinct_n`: repeated `"the cat the cat the cat"` -> low score `< 0.5`, diverse text -> `1.0`.
  - `holm_bonferroni([0.001, 0.02, 0.04, 0.20])` -> `[0.004, 0.06, 0.08, 0.20]`.
- [ ] **Step 2: Run `pytest tests/test_phase_a_upgrades.py -v` and confirm FAIL.**
- [ ] **Step 3: Implement the minimal, exact functions in `knowledge.py`, `trajectory.py`, `diversity.py`, `stats.py`.**
- [ ] **Step 4: Run `pytest -v` and confirm ALL tests pass.**

---

### Task 3: Unbiased Neutral External PPL Scorer (`mistralai/Mistral-7B-v0.3`)

**Files:**
- Modify: `src/metrics/fluency.py:1-64`
- Test: `tests/test_phase_a_upgrades.py`

**Interfaces:**
- Produces:
  - `ExternalPPLScorer(model_id: str, protocol: dict[str, Any], device_index: int = 0, precision: str | None = None)` — uses `get_hardware_profile(protocol, precision)` so it supports both `nf4` (T4) and `bf16` (3090).
  - `ExternalPPLScorer.score_nlls(texts: Sequence[str], max_length: int = 256) -> list[float]` — returns per-response mean cross-entropy NLL (`float("nan")` for `< 2` tokens).
  - `summarize_ppl_from_nlls(nlls: Sequence[float]) -> dict[str, float]` — returns `{mean_nll, geomean_ppl, median_ppl, mean_ppl, n_valid}` where `geomean_ppl = exp(min(mean_nll, 20.0))` and `median_ppl = exp(min(median_nll, 20.0))`. Keep `score_texts(...)` backward-compatible.

- [ ] **Step 1: Write failing unit test for `summarize_ppl_from_nlls` verifying single outlier robustness (`nlls=[2.0, 2.0, 2.0, 10.0]` -> `geomean_ppl << mean_ppl`, `median_ppl == exp(2.0)`).**
- [ ] **Step 2: Run pytest and confirm FAIL.**
- [ ] **Step 3: Update `src/metrics/fluency.py` with `score_nlls`, `summarize_ppl_from_nlls`, and `precision` support.**
- [ ] **Step 4: Run pytest and confirm PASS.**

---

### Task 4: White-Box `LLaDA-8B` Reverse Diffusion Sampler (`src/llada_sampler.py`)

**Files:**
- Create: `src/llada_sampler.py`
- Test: `tests/test_phase_a_upgrades.py`

**Interfaces:**
- Consumes: `LLaDAModelLM` (`outputs = model(input_ids=x, attention_mask=attn_mask)` returning `.logits` `[B, L_total, V]` with NO 1-position right shift).
- Produces:
  - `get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor` (exact official LLaDA integer transfer schedule distributing remaining masks evenly across `steps`).
  - `generate_llada_batch(model: Any, tokenizer: Any, prompts: list[str], max_new_tokens: int, steps: int, alg: str, temperature: float, top_p: float, block_length: int | None = None, alg_temp: float = 0.0, seed: int = 42, mask_token_id: int = 126336) -> dict[str, Any]`
  - Exact supported `alg` values:
    - `"origin"`: uniform random unmasking priority over currently masked tokens in active block.
    - `"maskgit_plus"` (alias `"low_confidence"`): highest sampled-token probability $p(x_0)$ (official LLaDA `low_confidence`).
    - `"topk_margin"`: highest $p_{(1)} - p_{(2)}$ margin.
    - `"entropy"`: lowest Shannon entropy $-\sum p \log p$ (highest negative entropy).
    - `"semi_ar_b32"`: sets `block_length = 32` (dividing `max_new_tokens` into `num_blocks = max_new_tokens // 32`, `steps_per_block = steps // num_blocks` so total NFEs == `steps`, using `maskgit_plus` / `low_confidence` inside each block — official LLaDA-Instruct setting!).
  - Exact return dict schema (100% identical to `generate_dream_batch`):
    `{sequences, gen_ids, texts, prompt_len, step_mask_entropy [B, T], unmask_steps [B, L_gen] (1..T), unmask_probs [B, L_gen]}`.
  - Memory discipline: compute `probs = F.softmax(block_logits.float(), dim=-1)` inside `@torch.no_grad()` per step, immediately extract `step_mask_entropy` and `chosen_probs` onto CPU, never append logit tensors to a list.

- [ ] **Step 1: Write failing unit tests in `tests/test_phase_a_upgrades.py` using a tiny deterministic mock `LLaDAModelLM` (vocab=64, `mask_token_id=63`) testing:**
  - All 5 regimes (`origin`, `entropy`, `maskgit_plus`, `topk_margin`, `semi_ar_b32`) on `max_new_tokens=64, steps=16` and `steps=64`.
  - Exact shapes (`gen_ids [B, 64]`, `step_mask_entropy [B, T]`, `unmask_steps [B, 64]`).
  - Every generated position unmasked exactly once (`(gen_ids != mask_token_id).all()`, `unmask_steps.min() >= 1`, `unmask_steps.max() <= T`).
  - For `semi_ar_b32`, block 0 positions (`0..31`) ALL have `unmask_steps <= T // 2` and block 1 positions (`32..63`) ALL have `unmask_steps > T // 2`, AND total forward calls (`model.call_count`) == `T` (exact iso-NFE!).
  - `unmask_probs` are finite in `(0, 1]`.
- [ ] **Step 2: Run pytest and confirm FAIL.**
- [ ] **Step 3: Implement `src/llada_sampler.py` cleanly (~160 lines).**
- [ ] **Step 4: Run pytest and confirm PASS.**

---

### Task 5: Iso-NFE `Semi-AR Block (B=32)` Wrapper for `Dream-7B`

**Files:**
- Modify: `src/model_loader.py` (add `generate_dream_semi_ar_batch` after `generate_dream_batch`)
- Test: `tests/test_phase_a_upgrades.py`

**Interfaces:**
- Produces:
  - `generate_dream_semi_ar_batch(model, tokenizer, prompts, max_new_tokens, steps, block_length=32, inner_alg="maskgit_plus", temperature=0.6, top_p=0.95, alg_temp=0.0, eps=1e-3, seed=42) -> dict[str, Any]`
  - Loops `b in range(num_blocks)` calling `model.diffusion_generate(cur_ids, attention_mask=cur_mask, max_new_tokens=block_length, steps=steps_per_block, alg=inner_alg, ...)` with a `DreamTrajectoryLogger` per block.
  - Stitches `unmask_steps` with offset `+ b * steps_per_block`, concatenates `gen_ids`, `unmask_probs`, `step_mask_entropy` across blocks, and verifies total NFEs == `steps`.

- [ ] **Step 1: Write failing unit test with a mock Dream model implementing `diffusion_generate` + hook calls, verifying exact iso-NFE step count, block-ordered `unmask_steps` (`block 0 <= T/2 < block 1`), and stitched shapes.**
- [ ] **Step 2: Run pytest and confirm FAIL.**
- [ ] **Step 3: Implement `generate_dream_semi_ar_batch` in `src/model_loader.py`.**
- [ ] **Step 4: Run pytest and confirm PASS.**

---

### Task 6: Benchmark Runner, Evaluator & Phase A Statistical Analyzer Upgrades

**Files:**
- Modify: `scripts/run_benchmark.py`
- Modify: `scripts/evaluate_run.py`
- Create: `scripts/analyze_phase_a.py`
- Test: `tests/test_phase_a_upgrades.py`

**Interfaces:**
- `scripts/run_benchmark.py` new/updated CLI flags:
  - `--protocol` (default `configs/r6_protocol.yaml`)
  - `--arch` choices `["dream", "llada", "ar"]`
  - `--precision` choices `["nf4", "bf16"]` (default from protocol)
  - `--temperature` (`float | None`, overrides protocol `decoding.temperature` for AR Temp Sweep!)
  - `--block-length` (`int | None`, default `32` when `alg == "semi_ar_b32"`)
  - Saves `precision`, `temperature`, `stop_token_ids`, `shift_logits` in `run_meta.json`, and passes model-specific `stop_token_ids`, `shift_logits`, `attention_mask_mode` to `mask_tau_active_pre_eos` & `compute_leave_entity_masked_prob`.
- `scripts/evaluate_run.py` upgrades:
  - `--protocol` (default `configs/r6_protocol.yaml`), `--ppl-model` (default `mistralai/Mistral-7B-v0.3`), `--precision {nf4,bf16}`
  - Computes and logs `normalized_recall`, `coverageqa_core105` subset stats, `geomean_ppl`, `median_ppl`, `mean_nll`, `trunc_rate`, `distinct_2`, `early_eos_token_frac`, `early_prefix_eos_rate` (using per-run `stop_token_ids` resolved from `run_meta.json`).
- `scripts/analyze_phase_a.py`:
  - Computes paired permutation tests (`n_perm=10000`) + bootstrap 95% CIs (`n_boot=10000`) + **Holm-Bonferroni adjusted p-values** + `R-THR_align` / `R-THR_step` with bootstrap CIs, and emits `PHASE_A_R5_DECISION_MEMO.md` + `phase_a_stats.json`.

- [ ] **Step 1: Write unit tests for CLI argument parsing, `evaluate_directory` on synthetic prediction/npz fixtures (for both Dream and LLaDA stop token IDs), and `analyze_phase_a` Holm-Bonferroni output.**
- [ ] **Step 2: Run pytest and confirm FAIL.**
- [ ] **Step 3: Implement updates in `scripts/run_benchmark.py`, `scripts/evaluate_run.py`, and create `scripts/analyze_phase_a.py`.**
- [ ] **Step 4: Run `pytest -q` and confirm ALL existing + new tests pass.**

---

### Task 7: Wave A0 End-to-End R1–R4 Smoke Gate & Portable Runbooks

**Files:**
- Create: `scripts/run_wave_a0_smoke.sh`
- Create: `scripts/run_wave_a1_t4.sh`
- Create: `scripts/run_wave_a2_fm3.sh`
- Create: `scripts/run_r6_full_3090.sh`

- [ ] **Step 1: Create `scripts/run_wave_a0_smoke.sh`** verifying on T4 (`--precision nf4`):
  1. `pytest -q` (R1)
  2. Download/verify `mistralai/Mistral-7B-v0.3` availability
  3. `smoke10` (`K=2`, `--max-items 4`) for:
     - `LLaDA-8B-Instruct` (`alg=entropy`, `--run-lem`)
     - `LLaDA-8B-Instruct` (`alg=semi_ar_b32`)
     - `Dream-7B-Instruct` (`alg=semi_ar_b32`)
     - `Meta-Llama-3.1-8B-Instruct` (`arch=ar`, `--temperature 0.8`)
  4. Resume check (re-running `LLaDA-8B-Instruct` prints `Nothing pending — already complete.`)
  5. Run `scripts/evaluate_run.py` with `--ppl-model mistralai/Mistral-7B-v0.3` on the smoke outputs and assert peak VRAM `<= 12.5 GB` & finite metrics (R2–R4).
- [ ] **Step 2: Create `scripts/run_wave_a1_t4.sh`** (Wave A1.1 + A1.2, resumable, tmux-safe):
  - **Wave A1.1 (~3.2 GPU-h on T4):**
    1. Re-evaluate all 10 existing `results/r5_pilot/*` directories with `mistralai/Mistral-7B-v0.3` PPL -> `results/phase_a_r5/r5_dream_qwen_mistral_eval.json`
    2. `Dream-Inst` & `Qwen-Inst` `INFINITY-CHAT100` pilot (`30q, K=8`) with `--open-prompt-mode unified_fewshot`
    3. `Qwen-Inst` AR Temp Sweep (`T=0.8`, `T=1.0`) on pilot `100q, K=8`
    4. `Dream-Inst` `semi_ar_b32` on `fm4_30, K=8`
  - **Wave A1.2 (~15 GPU-h on T4):**
    1. `LLaDA-8B-Base` (`pilot 100q, K=8, alg=entropy`)
    2. `LLaDA-8B-Instruct` (`pilot 100q, K=8, alg=entropy`, `--open-prompt-mode unified_fewshot`, `--run-lem`) + `InfChat 30q` `chat_template`
    3. `Meta-Llama-3.1-8B` (`pilot 100q, K=8`) & `Meta-Llama-3.1-8B-Instruct` (`pilot 100q, K=8` at `T=0.6, 0.8, 1.0` + `unified_fewshot` Open)
    4. `LLaDA-8B-Instruct` FM-3 PopQA pilot (`40q, K=8`, `T=32` & `T=16`, `--run-lem`)
    5. `LLaDA-8B-Instruct` FM-4 (`fm4_30, K=8`, `chat_template` Open) across `origin`, `maskgit_plus`, `topk_margin`, `semi_ar_b32` (and symlink/slice `entropy`)
  - Finish with `scripts/evaluate_run.py` (`Mistral-7B-v0.3`) + `scripts/analyze_phase_a.py` -> `results/phase_a_r5/PHASE_A_R5_DECISION_MEMO.md`.
- [ ] **Step 3: Create `scripts/run_wave_a2_fm3.sh`** (accepting `PRECISION=${1:-nf4}`):
  - Runs `PopQA Full (200q, K=8)` for `T in {64, 32, 16}` + `--run-lem` on `Dream-7B-Instruct` and `LLaDA-8B-Instruct` (`~7.6 GPU-h` T4 for `T=32,16` once `T=64` is cached, or `~5h` total on RTX 3090 `bf16`).
- [ ] **Step 4: Create `scripts/run_r6_full_3090.sh`** (`--precision bf16`, `batch_size_qa=4`, `batch_size_open=2`):
  - Stage 1: Matched `bf16` Quantization Sensitivity Audit (`pilot 100q` + `fm4_30` + `PopQA T=16`, ~5–6 GPU-h).
  - Stage 2: Full `445q` Twin Control + AR Temp Sweep + FM-4 5-regime Pareto across both model pairs (fully resumable if RTX 3090 session disconnects!).
- [ ] **Step 5: Execute `bash scripts/run_wave_a0_smoke.sh` on T4 and verify R1–R4 GREEN before launching Wave A1.**

---

## Verification & Promotion Summary

| Milestone | Verification Command | Promotion Criterion |
| :--- | :--- | :--- |
| **Wave A0 Done (R1–R4)** | `bash scripts/run_wave_a0_smoke.sh` | All unit tests PASS, `LLaDA`/`Llama`/`Dream semi_ar_b32`/`Mistral PPL` smoke runs exit 0, VRAM `<= 12.5 GB`, resume skips done IDs |
| **Wave A1.1 Done** | `python3 scripts/analyze_phase_a.py --wave a1_1` | Confounder checks logged (`Mistral PPL`, `unified_fewshot`, `Qwen` temp sweep, `Dream semi_ar_b32`) |
| **Wave A1.2 Done (Scope Freeze!)** | `python3 scripts/analyze_phase_a.py --wave a1` | `PHASE_A_R5_DECISION_MEMO.md` answers all 4 cards (A1-1..A1-4) and locks final Paper Thesis & PA-AMR targets |
| **Wave A2.1 Done (FM-3 Proof)** | `python3 scripts/analyze_phase_a.py --wave a2_fm3` | Holm-Bonferroni `p < 0.01` verdict on PopQA Full `200q` Head vs Tail asymmetry & LEM $\Delta C_{\text{wrong}}$ |
| **Wave A2.2–A2.4 Done (Paper Ready)** | `python3 scripts/analyze_phase_a.py --wave full` | Full `445q` Main Tables 1–3 + RTX 3090 `bf16` audit ($\rho \ge 0.90$) ready for ACL 2027 submission |
