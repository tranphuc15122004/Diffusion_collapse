# Phase A Closure Experiment Plan (`Step B0`) — FINAL LOCKED

> **Status (`2026-12-03`):** **FINAL LOCKED PLAN (`Hybrid`, `40 CU` hard cap, `Option B` continuous `S0 → S4`, 4-Tier Objective `E6 V2`).** Mirrors [implementation_plan.md](file:///home/tuantb/.gemini/antigravity-cli/brain/938df2bd-c6ea-439c-b07c-013eacbd7cbd/implementation_plan.md).
> **Story Continuity (`V3.2 → V3.3 FINAL`):** Keeps the exact two-bottleneck core story of [PROBLEM_SCOPE_V3.2.md](PROBLEM_SCOPE_V3.2.md) (*When to Stop / Usable Yield* + *In What Order to Unmask / Within-Valid Concentration*), restructured as **`Claim (C0–C5)` → `Experiment` → `Verified Result` → `Scope Limit`**, with the **Abstract written LAST** strictly from verified `CONFIRMED / NARROWED / DROPPED` tags.
> **Strict Leakage Rule:** Uses ONLY `val_unseen` (`20 CovQA + 20 InfChat`) and `short_suite` (`24q`). **`test_unseen` (`145q`) remains 100% untouched for Phase C.**

---

## 1. Locked Compute, Mechanism & Environment Specs

1. **Verified `TAPS`-Onset Target (`E3`):** `TAPS` activates at `progress = (step_idx+1)/T >= 0.10` (**step `4`** at `T=32`, **step `7`** at `T=64`). On saved `WS-5` trajectories, `Dream C01 (T=64)` commits **`64/64` (`100%`)** pos-0 `<eos>` at **exact step `7`** and `Dream C11` commits `41/41` at `step >= 4` (`T=32`) / `49/49` at `step >= 7` (`T=64`) (`C00`: `0/160`). Hence `E3` probes exact onset step `s*` and tests `--forbid-stop-at-pos0` across denoising while pos `0` remains masked.
2. **Locked Hybrid Dispatch (`172.18 CU` starting balance · `~26.4 CU` est. · `40.0 CU` hard stop cap → preserves `~146 CU` for Phase B & C):**
   - **Colab `A100-SXM4-40GB` (`39.5 GB`, `9.59 CU/hr`):** Primary GPU (`COLAB_CLI_REQUEST_TIMEOUT=60`).
   - **Colab `G4` (`RTX PRO 6000 Blackwell`, `94.97 GB`, `12.35 CU/hr`):** Automatic instant fallback if `A100` hits `503`.
   - **Colab `L4` / `T4`:** Rejected (`503` + insufficient/tight `BF16` VRAM headroom).
   - **Colab Session Pin (`30s`):** `pip install -q "transformers==4.57.6" "huggingface_hub==0.36.2" "accelerate==1.13.0"` to match [requirements.txt](../../requirements.txt). Pass `~/.cache/huggingface/token` securely without logging; run `colab stop` immediately after each batch (`Usage rate: 0.00/hr`).
   - **Modal Free Tier (`$0.00` billed):** Runs `S2 Track B` (`E1-LLaDA + E4 Base + PPL`) in parallel with Colab Track A.
   - **Local `Tesla T4` + CPU (`0 CU`):** Runs `S0`, `S1`, `E6 V2` Tiers 1/2/4 (`DeBERTa-v3-large NLI`, `contriever`, `e5-large-v2`), `BGE-M3` embeddings, `5,000` bootstrap/permutation stats, and `300 DPI` plots.

---

## 2. Experiments (`E1–E8`) & 4-Tier Objective `E6 V2`

| Exp | Claims | Exact Runs / Scope |
| :---: | :---: | :--- |
| **`E1`** | `C1, C3, C4` | Complete `2×2` (`C00, C01, C10, C11`) on `val_unseen` & `short_suite`: missing `Dream` (`5` val + `2` short) + `LLaDA` (`5` val + `2` short) = **`14` runs** + `Mistral` PPL (`10` val). |
| **`E2`** | `C1, C4` | Hyperparameter sensitivity on `CovQA val_unseen` (`T=L/2`, `K=8`): `Dream` (`C01/C11` × `sigma∈{0.05,0.10,0.30}` + `C10` × `min_gamma∈{0.2,0.6,0.8}` = `9`); `LLaDA` (`C11` × `sigma` + `C10` × `min_gamma` = `6`) = **`15` fast runs**. |
| **`E3`** | `C1` | `scripts/diag_dream_taps_onset.py` (`s*=4,7`, `sigma∈{0,0.05,0.10,0.20,0.30}`, `160` draws) + `Dream C01/C11` (`CovQA`, `T=L/2`) with `--forbid-stop-at-pos0` = **`1 diag + 2` runs**. |
| **`E4`** | `C4` | `4` parameter-matched `Base` checkpoints on `val_unseen` (`--prompt-mode unified_fewshot`): `Dream-7B-Base (C00)`, `LLaDA-8B-Base (C00)`, `Qwen2.5-7B-Base (AR)`, `Llama-3.1-8B-Base (AR)` = **`4` runs** + PPL. |
| **`E5+E8`** | `C1, C4` | **Unified chunk-0 reuse (`-25%` to `-38%` compute):** `--k 32 --start-chunk 1 --batch-size-qa 8` on `7` headline `CovQA val_unseen` configs (`Dream C00/C11`, `Qwen-AR`, `LLaDA C00/C11/const05`, `Llama-AR`), merging `WS-5` `chunk 0` → `K=8→16→24→32` reachability curves + `4` exchangeable `K=8` seed blocks + equal-hit rarefaction (`5k` bootstrap). |
| **`E6 V2`** | `C0, C4` | **4-Tier Bias-Free Objective Verifier Suite** *(zero author self-labeling; external blind dual-annotator human audit stays strictly in Phase C)*:<br>• **T1 (CPU, `0 CU`):** `4` deterministic `CovQA` matchers (`StrictExact_NFKD`, `Default`, `Relaxed`, `Fuzzy_F1`) + `MultiGroupHit%` + `athlete` check + alias-free `UniqueNormAnswers`.<br>• **T2 (`T4`, `0 CU`):** `DeBERTa-v3-large` NLI bidirectional entailment (`CovQA` synonyms + `InfChat` `NLI-Distinct Idea Clusters`).<br>• **T3 (Colab `A100`, `~1 CU`):** Third-family **`Mistral-7B-Instruct-v0.3`** (`T=0.0` JSON), gated by **`>= 90%` Adversarial Sanity Suite** (`topic_echo_false`, `numeric_entity_flip`, `incomplete_preamble`, `paraphrase_same_idea`, `CO2↔Carbon Dioxide`, `false_substring`), auditing `CovQA` matcher P/R/bias + `InfChat` Prompt Fulfillment & Set-Level Distinct Valid Ideas (`1..8`).<br>• **T4 (`T4`, `0 CU`):** Cross-embedder `SymValidPair`/`CondDissim` via `facebook/contriever` & `intfloat/e5-large-v2` (`Spearman rho`). |
| **`E7`** | `C2, C3` | Extend `WS-3 BF16` (`scripts/run_ws3_eos_intervention.py --dataset coverageqa`) to `15 CovQA` prompts on both `Dream` & `LLaDA` (`30` prompts pooled with `InfChat` + `n=60` `CovQA` hit/group rollouts + `40q` early-`<eos>` incidence scan) = **`2` runs**. |

---

## 3. Continuous Execution Schedule (`S0 → S4`) & Closure Gates (`P1–P7`)

| Stage | Scope | Hardware | Est. Runtime / CU |
| :---: | :--- | :--- | :---: |
| **`S0`** | Code edits + `pytest` (`100%` pass before GPU) | Local CPU | `~30m` / **`0 CU`** |
| **`S1`** | `E5` rarefaction + `E6 V2` Tiers 1, 2, 4 on existing `WS-5` runs | Local `T4` | `~20m` / **`0 CU`** |
| **`S2`** | Track A (Colab `A100`/`G4`): `E3` + `E1-Dream (7)` + `E4 Dream/Qwen (2)` + PPL + `E6-T3` (`Mistral` Judge)<br>Track B (Modal Free `$0`): `E1-LLaDA (7)` + `E4 LLaDA/Llama (2)` + PPL | Colab `A100`/`G4` + Modal Free | `~1.25h` / **`~12.0 CU`** |
| **`S3`** | `E2 (15)` + Unified `E5+E8 (7×24)` + `E7 (2)` (sequential per model family for warm HF cache) | Colab `A100`/`G4` | `~1.15h` / **`~11.0 CU`** (+`~3.4 CU` buffer) |
| **`S4`** | `BGE-M3` (`T4`) + `E6 V2` final + `5k` bootstrap + `4× 300 DPI` figs + **`PHASE_A_FINAL_REPORT.md` & `PROBLEM_SCOPE_V3.3_FINAL.md` (Abstract written LAST)** | Local `T4` | `~60m` / **`0 CU`** |

**Closure Gates (`P1–P7`):** Phase A is officially closed and Phase B authorized once `P1` (`E1+E3`), `P2` (`E2`), `P3` (`E4`), `P4` (`E5`), `P5` (`E6 V2` 4-tier pass), `P6` (`E8` 4-chunk stability), and `P7` (`E7` + `4` verified figures + `PROBLEM_SCOPE_V3.3_FINAL.md` with `CONFIRMED / NARROWED / DROPPED` tags & Abstract written LAST) are complete and logged.
