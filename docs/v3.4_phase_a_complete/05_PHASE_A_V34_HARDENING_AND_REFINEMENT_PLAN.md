# Phase A Hardening & Idea Refinement Implementation Plan (`V3.4 → V3.4.1`)

> **For agentic workers:** Execute task-by-task in strict wave order (**Wave 1 `0 CU` local → Wave 2 `~0.3–3.5 CU` A100 micro-probes → Wave 3 `V3.4.1` doc & story lock**). Steps use checkbox (`- [ ]`) syntax for tracking. Do NOT start Phase B full method ablations until **Gate M0 (Task 4)** settles whether `Step-1 Entropy Collapse` is real at active answer slots or an `<eos>`-canvas-averaging artifact.

**Goal:** Resolve all 5 Major Comments and 4 Minor Comments from the ACL-level peer review of `V3.4`, turning Phase A (`§1–§3`) into a reviewer-proof empirical foundation and calibrating the Phase B method design (`SAS + ETER + SN-COE`) before spending `24–34 CU` on Phase B ablations.

**Architecture:** Three sequential waves: (1) zero-CU local fixes (`nats → bits` normalization, `Pos-0 Commit Step` & `Dream EOS-shift` stratification, paired `C10 − C00` tests, and local T4 `Mistral-7B-v0.3` `GeoPPL`); (2) low-cost A100 micro-probes (`~0.3 CU` unified `Step-1 Pos-0 / Non-EOS` entropy probe in bits across all 6 dLLMs, plus `~2.5 CU` `LLaDA T=1.0 × Order-Only` & Block Diffusion open-ended sanity check); (3) honest calibration of `V3.4.1` claims (`C0–C6`), insights (`I1–I7`), title, and Phase B Gate B design based on Gate M0.

**Tech Stack:** Python 3.12/3.13, PyTorch (`Native BF16` on Colab A100; NF4/FP16 on local Tesla T4), `transformers` (`4.57.6` + `4.52.4` for SDAR), `pytest`, `numpy`.

**Spec:** [00_README_AND_V33_TO_V34_DELTA.md](00_README_AND_V33_TO_V34_DELTA.md), [01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.md](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.md), [02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md](02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md), [03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.md](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.md), [04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.md).

## Global Constraints

- **Zero leakage:** `test_unseen` (`145q` = `95 CovQA + 50 InfChat` in `configs/split_manifest.json`) MUST remain untouched (`0` runs) throughout this entire plan.
- **Statistical floor:** All permutation tests MUST use Monte Carlo `(b + 1) / (B + 1)` (`B = 10,000`, floor `p >= 0.0001`) via `src/metrics/stats.py` and Holm-Bonferroni (`holm_bonferroni`).
- **Entropy unit parity:** Every reported entropy MUST be in **bits (`log2`)**, explicitly tagged `raw` vs `post_T_top_p`, and measured over comparable position masks (`pos0`, `pos0_3`, `non_eos_argmax`).
- **Colab budget ceiling:** Total Colab A100 spend for Wave 2 MUST NOT exceed `5.0 CU` (leaving `>= 154 CU` for Phase B + Phase C).
- **Regression gate:** `python3 -m pytest -q` MUST remain 100% green after every task.

---

## Mapping: ACL Review Comments → Plan Tasks

| Review Finding | Severity | Addressed By | Cost |
| :--- | :---: | :--- | :---: |
| **Major 1:** `Step1 H_mask` `<eos>`-padding dilution (`64` vs `32`), `raw` vs `post-T`, `Dream` logged in `nats` not `bits` | Critical | **Task 1** (`nats→bits` fix) + **Task 4** (`probe_step1_entropy.py` + **Gate M0**) | `~0.3 CU` |
| **Major 2:** Over-claiming `LOCKED` on `n=20` `val_unseen` where `0/4` Card 2 & `0/4` Card 1 Instruct contrasts pass `p_holm < 0.05` | Major | **Task 6** (Reframe `C3–C5` as `VAL HYPOTHESIS-LOCKED`, confirmatory deferred to `test_unseen 145q`) | `0 CU` |
| **Major 3:** Claim `C4 / I3` (`EOSER` hidden cost vs `C00`) lacks paired `C10 − C00` test & quantitative `Pos-0 Commit Step` table | Major | **Task 1** (`pos0_commit_step`) + **Task 2** (`C10 − C00` paired contrasts & balanced framing) | `0 CU` |
| **Major 4:** `Dream` Card 2 has `ΔFirst EOS Step = +7.33` & `ΔAcc = -3.75%`; `LLaDA` lacks `2×2` (`T=1.0 × Order-Only`) causal cell | Major | **Task 1** (EOS-shift stratification on `Dream`) + **Task 5A** (`LLaDA T=1.0 × Order-Only`) | `~0.8 CU` |
| **Major 5:** Card 2 & Block Diffusion only measured on `CoverageQA` (0 open-ended `InfChat` / `short_suite` data) | Major | **Task 5B** (Block Diffusion + `Order-Only` on `InfChat` + `short_suite`) or explicit scope narrowing in **Task 6** | `~2.0 CU` |
| **Minor 1–4:** Missing `GeoPPL` on new `T=1.0` runs; `Cov Groups` sum vs mean ambiguity; `DAEDAL`/`RPD` parity; `nats` label fix | Minor | **Task 3** (Local T4 `GeoPPL`) + **Task 2** (table headers) + **Task 6** (doc sync & Phase C parity) | `0 CU` |

---

## Wave 1 — `0 CU` Local Fixes, Statistical Closure & Local T4 Fluency

### Task 1: Normalize Entropy Units (`nats → bits`), Add `Pos-0 Commit Step` & `Dream` EOS-Shift Stratification

**Files:**
- Modify: `src/trajectory_logger.py:60-73`
- Modify: `scripts/analyze_stage1_trajectories.py:80-290`
- Test: `tests/test_dream_hooks.py`, `tests/test_stage1_trajectories.py`

**Interfaces:**
- Modifies: `DreamTrajectoryLogger.logits_hook` so `step_mask_entropy` is recorded in **bits (`log2`)** matching `src/llada_sampler.py`.
- Adds in `scripts/analyze_stage1_trajectories.py`:
  - `compute_pos0_commit_step(unmask_steps: np.ndarray) -> float`
  - `stratify_order_control_by_eos_shift(control_dir: Path, cand_dir: Path, cov_qids: Sequence[str], covqa_meta: dict, stop_token_ids: Sequence[int], *, eos_shift_threshold: float = 2.0, k_limit: int = 8) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests for Dream entropy in bits, `pos0_commit_step`, and EOS-shift stratification**
  - In `tests/test_dream_hooks.py`: feed uniform logits over `V = 8` tokens into `DreamTrajectoryLogger.logits_hook`; assert `step_mask_entropy[0]` equals `math.log2(8) == 3.0` (bits, NOT `math.log(8) ≈ 2.079` nats).
  - In `tests/test_stage1_trajectories.py`: test `compute_pos0_commit_step` on a synthetic `(K=2, L=4)` array and `stratify_order_control_by_eos_shift` separating prompts with `ΔFirst EOS Step <= 2.0` vs `> 2.0`.
- [ ] **Step 2: Run targeted tests to verify they fail**
  - Run: `python3 -m pytest tests/test_dream_hooks.py tests/test_stage1_trajectories.py -v`
  - Expected: FAIL (`2.079 != 3.0` and missing functions).
- [ ] **Step 3: Implement minimal fixes**
  - In `src/trajectory_logger.py`: divide `-(probs * log_probs).sum(dim=-1)` by `math.log(2.0)` (import `math`) and document `bits (log2)` in docstring.
  - In `scripts/analyze_stage1_trajectories.py`:
    - Add `pos0_commit_step` (`bootstrap_ci` of per-prompt mean `unmask_steps[:, 0]`) to `analyze_run_trajectories` and as a column `Pos0 Step` in `TRAJECTORY_MECHANISMS.md`.
    - Clearly annotate existing legacy Dream `.npz` runs (`pre-v3.4.1`) as `raw nats` (or convert with `× 1/ln(2)` and label `raw bits (conv)` cleanly with a metadata flag) so no table ever mislabels nats as bits.
    - Add `stratify_order_control_by_eos_shift` output to `trajectory_mechanisms.json` and append a compact section `## Dream Order-Only EOS-Shift Stratification` to `TRAJECTORY_MECHANISMS.md` showing `ΔGroups` and `ΔAcc` on prompts where `ΔFirst EOS Step <= 2` vs `> 2`.
- [ ] **Step 4: Run tests & regenerate `TRAJECTORY_MECHANISMS.md` (`0 CU`)**
  - Run: `python3 -m pytest tests/test_dream_hooks.py tests/test_stage1_trajectories.py -v`
  - Run: `python3 scripts/analyze_stage1_trajectories.py --split val_unseen`
  - Verify `Pos0 Step` confirms whether `C10` shifts `pos-0` earlier than `C00` across all 20 prompts, and inspect `Dream` stratified EOS-shift results.

---

### Task 2: Add Direct Paired `C10 − C00` Contrasts & Clarify Table Denominators (`0 CU`)

**Files:**
- Modify: `scripts/analyze_matched_temp_control.py:234-338`
- Test: `tests/test_phase_b_stage1_colab.py` (or a new `tests/test_matched_temp_contrasts.py`)

**Interfaces:**
- Extends `contrast_specs` in `scripts/analyze_matched_temp_control.py` with 4 paired `C10 − C00` contrasts:
  - `eoser_cost_dream_t06`: `dream_c00_t06` vs `dream_c10_t06`
  - `eoser_cost_dream_t10`: `dream_c00_t10` vs `dream_c10_t10`
  - `eoser_cost_llada_t06`: `llada_c00_t06` vs `llada_c10_t06`
  - `eoser_cost_llada_t10`: `llada_c00_t10` vs `llada_c10_t10`
- Also computes `delta_rep4` and `p_rep4` for each contrast, and updates Table 1 header `Cov Groups` → `Cov Groups (Sum/20q)` so sum-over-20q vs per-prompt mean is unambiguous.

- [ ] **Step 1: Write unit test for contrast registry and report schema**
  - Assert `eoser_cost_{dream,llada}_{t06,t10}` keys exist in the contrast specification and `exact_mc_paired_perm_p` returns `>= 1/10001`.
- [ ] **Step 2: Implement the 4 `C10 − C00` contrasts + `ΔRep4` + header clarification in `scripts/analyze_matched_temp_control.py`**
  - Keep Holm-Bonferroni applied separately to the primary matched-temperature family vs the `C10 − C00` diagnostic family (or report both family-wise `p_holm` clearly so adding 4 diagnostic tests does not artificially inflate Holm penalties on the primary matched-T family!).
- [ ] **Step 3: Re-run `analyze_matched_temp_control.py` locally (`0 CU`) & run pytest**
  - Run: `python3 scripts/analyze_matched_temp_control.py`
  - Run: `python3 -m pytest -q`
  - Inspect exact CIs & `p_raw`/`p_holm` for `eoser_cost_*` on `ΔCovRecall@8`, `Rarefaction`, `ΔSymValidPair`, and `ΔRep4`.

---

### Task 3: Populate Unbiased `Mistral-7B-v0.3` `GeoPPL` on Local Tesla T4 (`0 CU` Colab)

**Files:**
- Modify: `scripts/analyze_matched_temp_control.py` (optional `--ppl-json` merge to display `GeoPPL` column in `MATCHED_TEMP_REPORT.md`)
- Create (if needed, or reuse directly): run existing `scripts/evaluate_run.py` on local Tesla T4 (`15 GB`, NF4 `Mistral-7B-v0.3`) over all 12 new `val_unseen` runs in `results/phase_b_matched_temp/val_unseen/`.

- [ ] **Step 1: Verify `scripts/evaluate_run.py` CLI flags for PPL-only / standard evaluation on 1 run**
  - Run: `python3 scripts/evaluate_run.py --help`
- [ ] **Step 2: Run local T4 `GeoPPL` evaluation on the 12 new Card 1 `val_unseen` runs (`0 CU` Colab)**
  - Covers: `val_{qwen,llama}_{inst,base}_ar_t06`, `val_{dream,llada}_{c00,c10,base_c00}_thalf_t10`.
  - Save JSON summary to `results/phase_b_matched_temp/card1_geoppl_summary.json`.
- [ ] **Step 3: Wire `GeoPPL` column into `MATCHED_TEMP_REPORT.md`**
  - Re-run `python3 scripts/analyze_matched_temp_control.py` and verify every `T=0.6` and `T=1.0` row in Table 1 has a verified `GeoPPL` score alongside `Rep4%` and `ShortComp`.

---

## Wave 2 — Low-Cost A100 Micro-Probes (`~0.3–3.5 CU` Total)

### Task 4 *(CRITICAL — Gate M0)*: Unconfounded `Step-1 Pos-0 / Non-EOS Entropy` Probe in Unified Bits (`~0.3 CU`)

**Files:**
- Create: `scripts/probe_step1_entropy.py`
- Modify: `scripts/run_phase_b_stage1_colab.py` (add standalone stage `--stage probe_step1_entropy`)
- Test: `tests/test_step1_entropy_probe.py`

**Interfaces:**
- Pure helper in `scripts/probe_step1_entropy.py`:
  ```python
  def summarize_step1_logits_entropy(
      logits_3d: torch.Tensor,
      *,
      mask_token_id: int,
      stop_token_ids: tuple[int, ...],
      temperatures: tuple[float, ...] = (0.6, 1.0),
      top_p: float = 0.95,
  ) -> dict[str, Any]:
      """Compute unified Shannon entropy in BITS (log2) for raw and post-(T, top_p) distributions:
      - pos0_bits: position 0 only (zero <eos> padding dilution)
      - pos0_3_bits: mean over positions 0..3
      - non_eos_slots_bits: mean strictly over positions where argmax(raw_probs) not in stop_token_ids
      - canvas_all_bits: full canvas mean (for direct comparison against legacy Step1 H_mask)
      - frac_eos_argmax: fraction of canvas positions whose step-1 argmax is already a stop token
      - pos0_eos_prob_raw: raw P(stop) at position 0
      """
  ```
- Runs **exactly 1 forward pass per prompt (`20` prompts × `6` dLLM checkpoints = `120` total forward passes, ~2 min on A100)** on `val_unseen CoverageQA` (`L=64` full-canvas for Dream/LLaDA; `b=32` Block 1 for SDAR/LLaDA2.0-mini, plus `pos0` and `pos0_3` which are 100% canvas-length-invariant!).
- Outputs: `results/phase_b_stage1_diagnostics/step1_entropy_probe.json` and `STEP1_ENTROPY_PROBE.md`.

- [ ] **Step 1: Write unit tests for `summarize_step1_logits_entropy`**
  - Verify uniform logits over `V = 16` give `4.0` bits (not nats) across `pos0`, `pos0_3`, `non_eos_slots`, `canvas_all`.
  - Verify a synthetic canvas with `pos 0..1` uncertain (`4.0` bits) and `pos 2..63` peaked on `<eos>` (`0.0` bits) yields `canvas_all_bits ≈ 0.125`, while `pos0_bits == 4.0` and `non_eos_slots_bits == 4.0` (proving the probe completely removes `<eos>` dilution!).
  - Verify `mask_token_id` is masked to `-inf` before softmax.
- [ ] **Step 2: Run test to verify failure, then implement `scripts/probe_step1_entropy.py` and wire `--stage probe_step1_entropy` into `scripts/run_phase_b_stage1_colab.py`**
  - Respect exact `transformers` version pins (`4.57.6` for Dream/LLaDA/LLaDA2, `4.52.4` for SDAR) and `shift_logits=True` for Dream (`out.logits[:, prompt_len-1 : prompt_len-1+L]`).
  - Run: `python3 -m pytest tests/test_step1_entropy_probe.py tests/test_phase_b_stage1_colab.py -v`
  - Run: `python3 scripts/run_phase_b_stage1_colab.py --stage probe_step1_entropy --dry-run`
- [ ] **Step 3: Execute `--stage probe_step1_entropy` on Colab A100 (`~2 min`, `~0.3 CU`) and sync results**
- [ ] **Step 4: Evaluate Gate M0 (MANDATORY DECISION POINT before Phase B)**
  - **Outcome M0-A (`LLaDA-Inst` `pos0_bits` / `non_eos_slots_bits` at `T=0.6` is genuinely collapsed relative to `LLaDA-Base`, `Dream-Inst`, `LLaDA2.0-mini`):** Keep *"Step-1 Answer-Slot Entropy Collapse"* in V3.4.1 story/title and keep **`ETER`** in Phase B.
  - **Outcome M0-B (`LLaDA-Inst` `pos0_bits` / `non_eos_slots_bits` is NOT collapsed — old `0.09` came mainly from `frac_eos_argmax > 0.90`):** **Retire *"Step-1 Entropy Collapse"* immediately** from title, `C5`, `I6`, and drop `ETER` in favor of targeting **early `<eos>` canvas dominance** (`frac_eos_argmax`) and **multi-step commitment lock-in**!

---

### Task 5 *(Recommended Micro-Probes — ~2.5–3.0 CU)*: Causal `LLaDA T=1.0 × Order-Only` Cell & Open-Ended Scope Check

**Files:**
- Modify: `scripts/run_phase_b_stage1_colab.py` (add `--stage probe_llada_order_t10` and optional `--stage probe_block_open_val`)
- Modify: `scripts/run_order_control.py` (add optional `--token-temp` flag defaulting to `TOKEN_TEMP = 0.6`, 100% backward-compatible with `run_plan.json` when `0.6`)
- Test: `tests/test_order_control.py`, `tests/test_phase_b_stage1_colab.py`

**Sub-tasks:**
- [ ] **Step 1 (5A — Closes Major 4b, `~0.8 CU`):** Add `--token-temp` (default `0.6`) to `scripts/run_order_control.py` and `--stage probe_llada_order_t10` (runs `LLaDA-Inst` paired control vs `Order-Only 0.20` at `T = 1.0`, `CovQA val_unseen`, `K = 32`, saved to `results/phase_b_order_control_t10/`).
  - Completes the exact `2×2` causal interaction `{T=0.6, T=1.0} × {alg_temp=0.0, 0.20}` on `LLaDA-Inst`, directly testing whether restoring token entropy unlocks order exploration!
- [ ] **Step 2 (5B — Closes Major 5, `~2.0 CU`, optional if scoping `C5` to factual QA):** Add `--stage probe_block_open_val` running `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`, `Dream-Inst`, and `LLaDA-Inst` (`control` vs `Order-Only`) on `val_unseen INFINITY-CHAT100 (20q, K=8, L=128, T=64)` + `short_suite (24q)` so we measure `Pairwise Cosine`, `Clean Rate`, `Rep4%`, and `ShortComp` under `Order-Only` and Block Diffusion before Phase B.
  - *(Decision shortcut: if conserving CU, run only 5A now and fold 5B into the first Phase B ablation sweep — in that case, Task 6 MUST explicitly scope `C5` to multi-answer factual QA until 5B runs.)*
- [ ] **Step 3: Verify unit tests & `--dry-run` (`0` touch `test_unseen`)**
  - Run: `python3 -m pytest -q`
  - Run: `python3 scripts/run_phase_b_stage1_colab.py --stage probe_llada_order_t10 --dry-run`
- [ ] **Step 4: Run approved Wave 2 stages together in ONE short Colab A100 session (`~15–20 min` total, `<= 3.5 CU`) and stop session immediately.**

---

## Wave 3 — Calibrate `V3.4.1` Claims, Insights, Story & Phase B Handoff

### Task 6: Update `docs/v3.4_phase_a_complete/` (`00` → `04`) to Reviewer-Hardened `V3.4.1`

**Files:**
- Modify: `docs/v3.4_phase_a_complete/00_README_AND_V33_TO_V34_DELTA.md`
- Modify: `docs/v3.4_phase_a_complete/01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.md`
- Modify: `docs/v3.4_phase_a_complete/02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md`
- Modify: `docs/v3.4_phase_a_complete/03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.md`
- Modify: `docs/v3.4_phase_a_complete/04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.md`

- [ ] **Step 1: Apply Gate M0 verdict (Major 1)**
  - Replace all `Step1 H_mask` numbers in Table 4 & `I6` with unified **bits** (`pos0_bits`, `non_eos_slots_bits`, `frac_eos_argmax`) from `STEP1_ENTROPY_PROBE.md`.
  - Update the working paper title and `C5`/`I6`/Phase B `ETER` component strictly according to **Outcome M0-A** vs **Outcome M0-B**.
- [ ] **Step 2: Recalibrate Claim statuses & statistical framing (Major 2)**
  - In `01_...md` §3: clearly separate **`CONFIRMED (Multi-Tier)`** (`C0–C2`) from **`HYPOTHESIS-LOCKED ON VAL (n=20; Confirmatory pending test_unseen 145q)`** (`C3–C5`).
  - Explicitly note Holm-adjusted `p_holm` values alongside `p_raw` in prose so zero numbers are cherry-picked.
- [ ] **Step 3: Upgrade `C4 / I3` with quantitative `C10 − C00` tests & `Pos-0 Commit Step` (Major 3)**
  - Add the 4 `eoser_cost_*` paired contrast rows + `Pos0 Step` column to `02_...md`, and frame `EOSER` accurately as a **two-way trade-off** (gains `InfChat SymValidPair` / `Cov Hits` at `T=0.6` while sacrificing `Cov Groups` and `T`-responsiveness).
- [ ] **Step 4: Disclose `Dream` EOS-shift stratification & `2×2` `LLaDA Order × Temp` results (Major 4 & Major 5)**
  - Report `Dream` `ΔFirst EOS Step = +7.33`, `ΔAcc = -3.75%`, and stratified `ΔGroups` transparently in `I6`.
  - Record `5A` (`LLaDA T=1.0 × Order-Only`) and either `5B` open-ended metrics or explicit factual-QA scope boundary on `C5`.
- [ ] **Step 5: Close all 4 Minor Comments**
  - Add `GeoPPL` column to Table 1 (`02_...md`), clarify `Cov Groups (Sum/20q)` across all tables, remove all `nats`-as-`bits` errors, and lock Phase C baseline parity (`DAEDAL` at matched temperature + `RPD` if prefix-entropy gating is used in Phase B) in `04_...md`.
- [ ] **Step 6: Final verification & clean commit**
  - Run: `python3 -m pytest -q` (expect 100% pass).
  - Verify `0` files matching `*test_unseen*` in `results/`.
  - Commit cleanly on `main`.

---

## Execution Order & Decision Summary

1. **Immediate (Local, `0 CU`, ~15–20 min):** Execute **Tasks 1 → 2 → 3** (`nats→bits`, `Pos0 Step`, `Dream EOS-shift` stratification, `C10 − C00` paired tests, and local T4 `GeoPPL`).
2. **One short Colab A100 burst (`<= 3.5 CU`, ~15–20 min):** Execute **Task 4** (`probe_step1_entropy.py`, `~0.3 CU`) + **Task 5A** (`LLaDA T=1.0 × Order-Only`, `~0.8 CU`) (+ optionally **Task 5B** `~2.0 CU`).
3. **Gate M0 + Doc Lock (`0 CU`):** Execute **Task 6** to finalize `V3.4.1`, then proceed directly into **Phase B** with zero methodological blind spots and `~155+ CU` remaining.
