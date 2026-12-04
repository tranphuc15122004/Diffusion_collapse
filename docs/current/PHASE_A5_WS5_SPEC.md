# Phase A.5++ (`WS-5`) Executable Protocol: `2×2` Factorial `EOSER × TAPS` & Falsification Gate

> **Purpose:** Pre-registered, reproducible protocol verifying whether combining `EOSER` (`arXiv:2509.23924`) and `TAPS` (NeurIPS 2026, `arXiv:2601.22629`) resolves decoding-time homogenization and length/repetition trade-offs under **truly unseen validation prompts**, *before* investing in any new Phase B controller.
> **Split Governance:** Strictly governed by [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json) (`dev_touched` for port debugging/screening; `val_unseen` `40q` for confirmation; `test_unseen` `145q` untouched until Phase C).
> **Estimated Modal Budget:** `~$1.5 – $3.0` free credits (`$0` billed; remaining pool `~$63.81`).

---

## 1. Exact Executable Configuration Table (No Unspecified Port Choices)

To eliminate strawman ports and factorial ambiguity, every run locks the exact parameters below:

| Parameter | `C00` (Shared Base) | `C01` (`TAPS` Adapted) | `C10` (`EOSER` Ranking) | `C11` (`EOSER × TAPS`) | Native-Recipe Sanity *(Exploratory / Cost Control)* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Models** | `Dream-7B-Inst`, `LLaDA-8B-Inst` | Same | Same | Same | Same |
| **Budgets** | `T = L` (`96.0` mean NFE), `T = L/2` (`48.0`) | Same | Same | Same | `Dream TAPS (origin)`; `EOSER + ASS` (dynamic NFE) |
| **Shared Base Sampler** | `maskgit_plus` / `low_confidence` (`alg_temp = 0.0`) | `maskgit_plus` / `low_confidence` (`alg_temp = 0.0`) | `maskgit_plus` / `low_confidence` (`alg_temp = 0.0`) | `maskgit_plus` / `low_confidence` (`alg_temp = 0.0`) | `TAPS` paper native (`origin` Dream, `low_confidence` LLaDA) |
| **EOSER Mechanism** | None (`gamma_s = 1.0`) | None (`gamma_s = 1.0`) | **`c_i <- gamma_s * c_i` on confidence ranking if `x_hat_i in stop_ids`** *(exact `yjyddq/EOSER-ASS-RL` operator; NOT `-1e4` logit mask)* | Same as `C10` | Compare `EOS-logit-ramp` ablation on `dev_touched` only |
| **EOSER Confidence Source & Stop IDs** | Raw un-penalized `p_sample(x_hat_i)` | Same | Same `p_sample` source + full `stop_token_ids` per model from `configs/r6_protocol.yaml` | Same | Same |
| **TAPS Mechanism** | None (`sigma = 0.0`) | **Prompt-span conditioning embedding perturbation -> rescale -> clean mix (`psi`) -> token-norm projection** (`arXiv:2601.22629v3` §3.4 / App. A: `sigma=0.20`, `psi=0.90`, cosine window `[0.90, 0.30]` along forward denoising progress `1 - t/T`) | None (`sigma = 0.0`) | Same as `C01` | Verify padding-token mask (`attention_mask==1` prompt tokens only; never perturb `[MASK]` generation slots) |
| **Backbone Shift & RNG Separation** | Dream `logits` shifted 1 pos (`model_loader.py`); LLaDA unshifted (`llada_sampler.py`) | Noise RNG seeded per `(item_id, k, step)` **independent** of token/order RNG | Same independent token RNG | Independent noise RNG + token RNG | Verify `gamma_s = 1.0` & `sigma = 0.0` restore `C00` bit-for-bit at fixed seed |

---

## 2. Two-Stage Execution & Expanded Validation Suites (`~$1.5 – $3.0`)

### Stage 1 — Port Verification & Factorial Screening (`~$1.5`, `dev_touched`: `fm4_30`)
1. **CPU / Local `T4` Unit & Identity Tests (`$0`):**
   - `EOSER` identity check: `gamma_s == 1.0` equals `C00` bit-for-bit; `c_i` only scales positions where `x_hat_i in stop_ids` (no logit masking); verify `EOSER` has zero unintended effect on `origin` if ranking is unused.
   - `TAPS` identity check: `sigma == 0.0` equals `C00` bit-for-bit; perturbation touches **only non-pad prompt embeddings**; token norms preserved post-projection; perturbation vanishes in final steps (`psi -> 0`).
2. **`2×2` Factorial Matrix on `dev_touched` (`12` new runs + identity-verified `C00` reuse = `16` cells):**
   - `Dream-7B-Inst` & `LLaDA-8B-Inst` × `{T=L, T=L/2}` × `{C01 TAPS, C10 EOSER, C11 EOSER+TAPS}` (+ `C00` identity verification).
   - Native-recipe sanity checks (`TAPS Dream origin` & `EOSER + ASS` dynamic NFE) within remaining screening budget (`<= $1.5` total).

### Stage 2 — Truly Unseen Validation + Short-Answer Suite + `WS-3 BF16` (`~$1.5`)
*(Only promote winning baseline/candidate cells + strongest controls from Stage 1 — NEVER draw final conclusions from `fm4_30` alone!)*
1. **`val_unseen` (`40q`: `20 CovQA + 20 InfChat`, `K=8` from [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)):** Run best `C11 (EOSER+TAPS)` vs strongest controls (`C00`, `(ON, ON)`, `const05`, `DAEDAL` / `Explicit LTR`) at `T = L/2` (and `T = L` for candidate winner).
2. **Expanded Short-Answer Constraint Suite (`20–30` verifiable constraint prompts, pre-locked before seeing outputs):**
   - Covers single-line titles (`<= N` chars), one-sentence phonemic/structural constraints, single-entity QA, numeric outputs, and short fixed-item lists — replacing the `n=2` (`infchat_032, 035`) case-study limitation with verifiable programmatic compliance + `ShortOutputRate`.
3. **`WS-3` Replication in Native `BF16` on BOTH `Dream-7B-Inst` & `LLaDA-8B-Inst`:**
   - Replace the `NF4` 5-prompt `Dream` T4 probe with pre-registered deterministic state selection (`seed=42`, matched non-EOS content tokens beyond punctuation, bidirectional distance `j < i*` and `j > i*`, prompt-level bootstrap CIs, and rollout completion correctness).

---

## 3. Symmetric Metrics & Diagnostic Guardrails (Zero AR/dLLM Asymmetry)

All runs are evaluated symmetrically via `src/metrics/knowledge.py` & `src/metrics/h1_h2.py` (resampling strictly at **prompt level**, never treating `K=8` responses or `28` pairs as independent):

1. **Primary Outcome (`SymValidPair` + Decomposed Components, Non-Stubbing Paired):**
   - Report **`CleanValidRate` (`SymClean%`)**, **`ValidPairFrac`**, **`CondDissim`**, **`SymValidPair`**, and common-support **`SymValidVS m=4 (n_common)`**.
   - *(Audit note: raw `SymValidPair` can be inflated by short unfulfilled stubs—e.g. `EGI (OFF)` `0.261` with `Short<12w = 47.5%`—so primary outcome gains only count when paired with elaborative-prompt non-stubbing & compliance below.)*
2. **Mandatory Non-Skippable Quality & Format Constraints:**
   - `Rep4% < 0.02` (hard failure if `>= 0.05`),
   - `SpuriousRefusal <= 0.05`,
   - **`ShortOutputRate (words < 12)`** bounded near AR reference on elaborative prompts + **`EarlyPunctCutoff` (`words < 60` excluding 128-token budget clipping, stratified `prose` vs `list_or_title`)** + **Prompt-Constraint Compliance (`>= 0.85`)** on the expanded Short-Answer Suite,
   - **`CovQA NormRecall@8`** plus synthetic-drift-calibrated **`BGE-M3 Prompt–Response Alignment`** and **per-response correctness audit** (addressing substring alias inflation in `CovQA Precision@8`).
   - **`Prompt-Macro GeoPPL`** + `Distinct-2` strictly as diagnostic fluency guardrails; plus explicit **Cost–Quality Frontier** reporting (`Mean NFE`, `total masked canvas length`, latency).

---

## 4. Four Pre-Committed Scientific Decision Rules (Replacing the `4/5` Rule)

| Outcome State on `val_unseen` | Exact Empirical Signature | Mandatory Decision |
| :--- | :--- | :--- |
| **State 1 — Port Defect Detected** | `gamma=1` or `sigma=0` violates `C00` identity, native sanity (`origin`/`ASS`) diverges severely from published behavior, or padding/shift bug found. | **STOP & FIX PORT** before any inference claim. |
| **State 2 — Underpowered / Inconclusive** | `95%` prompt-level bootstrap CI overlaps zero/threshold or `n_common` too sparse to distinguish `C11` vs controls. | **DO NOT OVERCLAIM**; expand validation prompts within budget before deciding Phase B. |
| **State 3 — Existing Baseline Succeeds (No-Go for New Method)** | `C11 (EOSER+TAPS)` or `const05` / `Explicit LTR` meets **ALL mandatory quality constraints** (`Rep4 < 0.02`, `Refusal <= 0.05`, `Short-Answer Compliance`, no `PunctCutoff` prose spike, `CovQA` preserved) AND reaches primary valid-diversity target on `val_unseen` at both `T=L` and `T=L/2`. | **DO NOT BUILD NEW CONTROLLER.** Lock paper as *"Diagnosis + Symmetric Benchmark + Recovery Conditions"* for ACL 2027 Special Theme and proceed directly to Phase C (`test_unseen` + Human Audit). |
| **State 4 — Reproducible Gap Confirmed (GO to Phase B)** | Across `val_unseen` (prompt-level CI), `C11 (EOSER+TAPS)` reproducibly violates at least one mandatory quality constraint (e.g., short-answer overshoot / `Rep4 >= 0.03` / prose cutoff / `T=L/2` collapse) OR trails valid-diversity target with non-overlapping prompt-level CI. | **PROCEED TO PHASE B**, proving the state-dependent controller varies EOS risk at *identical* step $t$ based on prefix state and predicts human/constraint quality on unseen prompts. |
