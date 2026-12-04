# Phase A.5++ (`WS-5`) Complete Empirical Report & Phase B Gate Verdict

> **Date:** `2026-12-02`
> **Scope & Protocol:** Executed strictly per [PROBLEM_SCOPE_V3.2.md](PROBLEM_SCOPE_V3.2.md) (originally triggered under [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md)), [PHASE_A5_WS5_SPEC.md](PHASE_A5_WS5_SPEC.md), and [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json) (`445q`, `seed=42`).
> **Hardware / Precision:** Modal `NVIDIA A100-40GB / 80GB` (`Native BF16` generation + `Mistral-7B-v0.3` PPL scoring) & local `Tesla T4` (`BAAI/bge-m3` embeddings + prompt-level bootstrap/permutation stats).
> **Official Decision Verdict:** **`State 4 — Reproducible Gap Confirmed (GO TO PHASE B)`** *(bounded diagnostic + mechanism pilot)*.

---

## 0. Executive Verdict (`State 4 — Prespecified Trigger Met on Dream`)

All `19` Stage 1 (`fm4_30`, `20q` per run: `10` Dream + `9` LLaDA), `16` Stage 2 `val_unseen` (`40q`: `20 CovQA + 20 InfChat`), `12` short-answer runs (`12` configs × `24q` × `K=8`, distinct from the `19 + 16 = 35` runs evaluated by `Mistral-7B-v0.3`), and `2` native `BF16` bidirectional `WS-3` causal probes (`15` `val_unseen` prompts each on `Dream-7B-Inst` and `LLaDA-8B-Inst`) completed cleanly (`exit 0`, `$0.00` Modal billed cost across all 3 accounts).

**Why `State 4` (Prespecified Trigger Met on Dream; Individual `n=20` Contrasts Reported Precisely):**
1. **All Prespecified Identity and Sanity Checks Passed (Not `State 1`):**
   - `tests/test_ws5_samplers.py` + Phase A.5+ suite passed **`22 passed in 4.97s`** on synthetic models, verifying bit-for-bit identity for `gamma=1.0` (`EOSER`) and `sigma=0.0` (`TAPS`), strict prompt-only non-pad masking (`attention_mask == 1`), norm preservation, and cosine decay.
   - *(Porting boundary disclosure)*: `EOSER` exact position-ranking operator (`c_i <- gamma_s * c_i`) is faithful; in our shared pipeline `p_sample` reflects temperature/top-p sampling probabilities and checkpoint `stop_token_ids` whereas upstream `yjyddq/EOSER-ASS-RL` scores raw `softmax(logits)`. Thus Stage 1/2 represents a controlled port into a shared protocol rather than an identical script rerun.
   - `C00` (`ws5_dream_c00_tfull`, `ws5_llada_c00_tfull`) reproduced `FM4` `maskgit_plus` distributions (`mean_eblr`: Dream `0.117 vs 0.114`, LLaDA `0.349 vs 0.348`), `EOSER + ASS` ran cleanly at **`mean_nfe = 6.5`**, and native `TAPS (origin)` reproduced high conditional dissimilarity (`0.517`) paired with low clean rate (`0.300`).
2. **State 4 Triggered Reproducibly on `Dream C11` (`EOSER + TAPS`); No Tested Config Satisfied `State 3`:**
   - *(Power & scope caveat)*: Stage 1 has `n=10` prompts per outcome type and Stage 2 `val_unseen` has `n=20 InfChat + 20 CovQA` (several pairwise `n=20` contrasts are inconclusive, and stand-alone `C10 (EOSER)` was not yet evaluated on Stage 2 `val_unseen` / `short_suite`). Under the pre-committed `State 4` rule (requiring verified violation of at least one mandatory constraint with prompt-level 95% CI evidence), **Dream `C11` triggers `State 4`**, while no evaluated config satisfies `State 3`:
   - **`C11 (EOSER + TAPS)` — Promoted Stage 2 Candidate:**
     - **Fails `Rep4% < 0.02` on Dream (`InfChat`, prompt-level 95% CIs above `0.02`):** `mean_rep4` *(mean per-response 4-gram repeat fraction, NOT "% of responses looping")* is **`0.0618 [0.0315, 0.0979]`** at `T=L` (`p_holm = 0.0026` vs `Qwen-AR` `0.002`) and **`0.0701 [0.0329, 0.1147]`** at `T=L/2` (`p_holm = 0.0066`). On LLaDA, point estimates also exceed `0.02` (`0.0333 [0.0144, 0.0552]` at `T=L`; `0.0271 [0.0126, 0.0429]` at `T=L/2`), though prompt-level CIs cross `0.02` (`p_holm = 0.0100` vs `LLaDA C00 0.001` at `T=L/2`).
     - **Fails Short-Answer Compliance on Dream (`24q`):** **`0.604 [0.422, 0.771]`** (`Overshoot = 0.339`, `MeanWords = 19.7`) vs `Qwen-AR 0.995 [0.984, 1.000]` (`MeanWords = 8.0`). On LLaDA `short_suite` (`T=L/2`), `C11` and `Llama-AR` observe identical sample counts (`166/192 = 0.8646`; paired prompt bootstrap difference `0.000 [-0.146, +0.146]`).
     - **Leaves High `<12`-word Short Outputs on Dream (`val_unseen`):** `Short<12w = 0.438` vs `Qwen-AR 0.150` (`p_holm = 0.0048`), with `EarlyCut = 0.100`.
     - **Degrades `CovQA NormRecall@8` vs AR References:** Dream `C11` reaches `0.104` at `T=L` (`p_holm = 0.0432` vs `Qwen-AR 0.210`) and `0.123` at `T=L/2` (`p_holm = 0.0880`); LLaDA `C11` reaches `0.117` at both budgets (`p_holm = 0.0112` at `T=L`, `p_holm = 0.0260` at `T=L/2` vs `Llama-AR 0.279`), and trails `Llama-AR` `SymValidPair` at `T=L` (`0.072 vs 0.178`, `p_holm < 0.0002`, `0/5000` MC permutations; `0.096 vs 0.178`, `p_holm = 0.1066` at `T=L/2`).
   - **Hard Prompt-Agnostic Suppression (`ON+ON`, `const05`) Catastrophically Overshoots `short_suite`:**
     - Dream compliance drops to `0.115` (`ON+ON`, `Overshoot = 0.880`, `mean_rep4 = 0.194`) and `0.141` (`const05`, `Overshoot = 0.854`); LLaDA drops to **`0.005`** (`Overshoot = 0.984–0.990`, `mean_rep4 = 0.121–0.129`). Both also exceed `0.02` `mean_rep4` on `val_unseen` (`0.044–0.070`).
   - **`DAEDAL` Preserves `short_suite` (`0.911 / 0.974`) & Low `mean_rep4` (`0.017 / 0.012`), Yet Trails AR `SymValidPair` on `val_unseen`:**
     - Dream `SymValidPair = 0.074` (`Short<12w = 0.450`, `CovQA NormRecall = 0.223`), LLaDA `SymValidPair = 0.090` (`Short<12w = 0.350`, `CovQA NormRecall = 0.160`, vs AR `0.149 / 0.178`).
   - **`Explicit LTR` Recovers `SymValidPair` (`0.150 / 0.106`), Yet Degrades Fluency/Repetition Guardrails:**
     - Elevated `mean_rep4` (`0.059 / 0.107`), elevated `EarlyCut` (`0.163 / 0.125`), and high perplexity (`MacroGeoPPL = 35.24 / 18.23` vs AR `9.62 / 6.77`).
   - **`TAPS` Alone (`C01`) Without EOS Control Backfires on `Dream` `maskgit_plus`:**
     - Prompt-embedding perturbation without EOS suppression degrades Dream `SymClean%` (`0.700 -> 0.300`) and `SymValidPair` (`0.101 -> 0.019`, `CovQA NormRecall 0.200 -> 0.013`, **`64/80` empty CovQA draws committing stop token `151643` at pos 0**), whereas LLaDA `C01` (`0.062 / 0.082`) does not exhibit that empty-output collapse.

---

## 1. Stage 1 — `2×2` Factorial `EOSER × TAPS` Screening (`fm4_30`, `K=8`)

Shared base sampler: `maskgit_plus` (`low_confidence`, `alg_temp = 0.0`), `T=L` (covqa `64`, infchat `128`, **run avg `96.0` NFE**) & `T=L/2` (covqa `32`, infchat `64`, **run avg `48.0` NFE**), plus native sanity runs (`EOSER + ASS`, `Dream TAPS origin`). Raw table from [WS5_COMPLETE_REPORT.md](../../results/phase_a5_ws5/WS5_COMPLETE_REPORT.md):

| Run | `SymClean%` | `PairFrac` | `CondDissim` | **`SymValidPair`** | `SymVS m=4 (n)` | `Short<12w` | `EarlyCut` | `Rep4%` | `Align` | `MacroGeoPPL` | `Mean NFE (run avg)` | `Cov NormRec / Prec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ws5_dream_c00_tfull` | 0.700 | 0.700 | 0.144 | **0.101** | 1.889 (7) | 0.963 | 0.075 | 0.000 | 0.559 | 18.46 | 96.0 | 0.200 / 0.750 |
| `ws5_dream_c01_taps_tfull` | 0.300 | 0.300 | 0.064 | **0.019** | 1.436 (3) | 1.000 | 0.100 | 0.000 | 0.559 | 31.80 | 96.0 | 0.013 / 0.100 |
| `ws5_dream_c10_eoser_tfull` | 0.775 | 0.714 | 0.167 | **0.104** | 2.131 (8) | 0.225 | 0.025 | 0.064 | 0.651 | 6.83 | 96.0 | 0.200 / 0.850 |
| `ws5_dream_c11_combo_tfull` | 0.800 | 0.725 | 0.202 | **0.138** | 2.338 (9) | 0.412 | 0.125 | 0.051 | 0.580 | 8.47 | 96.0 | 0.163 / 0.783 |
| `ws5_dream_c00_thalf` | 0.700 | 0.700 | 0.180 | **0.126** | 2.130 (7) | 0.925 | 0.175 | 0.000 | 0.547 | 23.19 | 48.0 | 0.237 / 0.767 |
| `ws5_dream_c01_taps_thalf` | 0.388 | 0.375 | 0.086 | **0.033** | 1.606 (4) | 1.000 | 0.200 | 0.000 | 0.568 | 31.26 | 48.0 | 0.013 / 0.100 |
| `ws5_dream_c10_eoser_thalf` | 0.812 | 0.739 | 0.203 | **0.147** | 2.372 (9) | 0.287 | 0.075 | 0.042 | 0.646 | 11.81 | 48.0 | 0.188 / 0.850 |
| `ws5_dream_c11_combo_thalf` | 0.775 | 0.661 | 0.240 | **0.139** | 2.493 (9) | 0.450 | 0.163 | 0.066 | 0.602 | 12.51 | 48.0 | 0.125 / 0.500 |
| `ws5_dream_eoser_ass` | 0.575 | 0.443 | 0.240 | **0.127** | 2.699 (6) | 0.275 | 0.150 | 0.207 | 0.639 | 18.42 | 6.5 | 0.225 / 0.727 |
| `ws5_dream_taps_origin_tfull` | 0.300 | 0.082 | 0.517 | **0.042** | 3.477 (1) | 0.775 | 0.087 | 0.013 | 0.463 | 29.13 | 96.0 | 0.188 / 0.698 |
| `ws5_llada_c00_tfull` | 0.662 | 0.636 | 0.072 | **0.049** | 1.440 (7) | 0.700 | 0.087 | 0.003 | 0.609 | 21.98 | 96.0 | 0.237 / 0.817 |
| `ws5_llada_c01_taps_tfull` | 0.700 | 0.700 | 0.089 | **0.062** | 1.506 (7) | 0.725 | 0.125 | 0.001 | 0.607 | 23.73 | 96.0 | 0.237 / 0.817 |
| `ws5_llada_c10_eoser_tfull` | 0.887 | 0.875 | 0.092 | **0.082** | 1.810 (9) | 0.200 | 0.000 | 0.004 | 0.694 | 8.65 | 96.0 | 0.212 / 0.850 |
| `ws5_llada_c11_combo_tfull` | 0.875 | 0.854 | 0.086 | **0.076** | 1.790 (9) | 0.200 | 0.000 | 0.005 | 0.695 | 7.77 | 96.0 | 0.237 / 0.842 |
| `ws5_llada_c00_thalf` | 0.775 | 0.754 | 0.110 | **0.084** | 1.788 (8) | 0.688 | 0.125 | 0.003 | 0.636 | 23.04 | 48.0 | 0.275 / 0.775 |
| `ws5_llada_c01_taps_thalf` | 0.787 | 0.754 | 0.119 | **0.082** | 1.797 (8) | 0.688 | 0.138 | 0.001 | 0.647 | 40.44 | 48.0 | 0.275 / 0.775 |
| `ws5_llada_c10_eoser_thalf` | 0.688 | 0.607 | 0.115 | **0.080** | 2.052 (7) | 0.312 | 0.062 | 0.088 | 0.632 | 8.25 | 48.0 | 0.225 / 0.833 |
| `ws5_llada_c11_combo_thalf` | 0.738 | 0.686 | 0.119 | **0.087** | 2.058 (7) | 0.325 | 0.075 | 0.086 | 0.635 | 8.29 | 48.0 | 0.225 / 0.783 |
| `ws5_llada_eoser_ass` | 0.662 | 0.554 | 0.199 | **0.121** | 2.469 (7) | 0.263 | 0.138 | 0.108 | 0.642 | 25.15 | 6.5 | 0.287 / 0.767 |

**Key `2×2` Factorial Findings:**
- **`Dream T=L` & `T=L/2`:** Statistically significant **nominal** Stage 1 screening interaction (`n=10`) for `EOSER × TAPS` on `SymValidPair` (`+0.115 [+0.030, +0.206]`, `p=0.0286` at `T=L`; `+0.085 [+0.034, +0.149]`, `p=0.0066` at `T=L/2`) and `CovQA NormRecall` (`+0.150, p=0.0288`; `+0.163, p=0.0326`). Crucially, the interaction reflects **`TAPS` alone collapsing Dream** (`C00 -> C01`: `SymValidPair 0.101 -> 0.019`, `SymClean% 0.700 -> 0.300`, `64/80` empty CovQA outputs) while `EOSER` restores length/elaboration (`Short<12w -0.550, p_holm=0.0156`), **not** `C11` beating `C10` (`C10 -> C11`: `+0.033, p_holm=0.2250` at `T=L`; `-0.007, p_holm=1.000` at `T=L/2`; and CovQA `NormRecall` drops `0.200 -> 0.163` at `T=L`, `0.188 -> 0.125` at `T=L/2`). Meanwhile `TAPS` partially re-shortens `EOSER` (`Short<12w`: `0.225 -> 0.412` at `T=L`, `0.287 -> 0.450` at `T=L/2`).
- **`LLaDA T=L` & `T=L/2`:** Interaction is near zero (`-0.019, p=0.411` at `T=L`; `+0.010, p=0.077` at `T=L/2`). `EOSER` drives the elaboration gain (`Short<12w`: `0.700 -> 0.200`), while at `T=L/2` `EOSER` and `C11` increase repetition (`Rep4% = 0.088 / 0.086`).
- **Native Sanity Checks (`EOSER + ASS` & `TAPS origin`):** `EOSER + ASS` runs at `6.5` run-avg NFE yet raises `Rep4%` (`0.207` Dream, `0.108` LLaDA) and PPL (`18.42 / 25.15`). `Dream TAPS (origin)` achieves `CondDissim=0.517` only on `8.2%` valid pairs (`SymClean%=0.300`, `MacroGeoPPL=29.13`).

---

## 2. Stage 2 — Truly Unseen Validation (`val_unseen`: `20 CovQA + 20 InfChat`, `K=8`)

| Run | `SymClean%` | `PairFrac` | `CondDissim` | **`SymValidPair`** | `SymVS m=4 (n)` | `Short<12w` | `EarlyCut` | `Rep4%` | `Align` | `MacroGeoPPL` | `Mean NFE (run avg)` | `Cov NormRec / Prec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ws5_val_dream_c00_thalf` | 0.806 | 0.800 | 0.103 | **0.082** | 1.846 (16) | 0.650 | 0.019 | 0.007 | 0.646 | 39.85 | 48.0 | 0.167 / 0.610 |
| `ws5_val_dream_c11_tfull` | 0.806 | 0.689 | 0.153 | **0.105** | 2.047 (19) | 0.394 | 0.062 | 0.062 | 0.662 | 11.07 | 96.0 | 0.104 / 0.542 |
| `ws5_val_dream_c11_thalf` | 0.787 | 0.677 | 0.210 | **0.139** | 2.263 (18) | 0.438 | 0.100 | 0.070 | 0.653 | 14.14 | 48.0 | 0.123 / 0.541 |
| `ws5_val_dream_const05_tfull` | 0.700 | 0.536 | 0.178 | **0.076** | 2.334 (18) | 0.031 | 0.019 | 0.070 | 0.684 | 5.02 | 96.0 | 0.227 / 0.620 |
| `ws5_val_dream_daedal` | 0.769 | 0.695 | 0.106 | **0.074** | 1.871 (16) | 0.450 | 0.044 | 0.017 | 0.662 | 15.96 | 49.8 | 0.223 / 0.654 |
| `ws5_val_dream_ltr_thalf` | 0.812 | 0.682 | 0.212 | **0.150** | 2.525 (18) | 0.206 | 0.163 | 0.059 | 0.664 | 35.24 | 48.0 | 0.192 / 0.640 |
| `ws5_val_dream_on_on_thalf` | 0.781 | 0.634 | 0.181 | **0.092** | 2.286 (18) | 0.019 | 0.019 | 0.058 | 0.679 | 5.81 | 48.0 | 0.223 / 0.508 |
| `ws5_val_qwen_ar_t10` *(Ref)* | **0.988** | **0.975** | 0.153 | **0.149** | 2.221 (20) | 0.150 | 0.094 | **0.002** | 0.661 | **9.62** | — | **0.210 / 0.627** |
| `ws5_val_llada_c00_thalf` | 0.787 | 0.755 | 0.097 | **0.062** | 1.664 (15) | 0.681 | 0.087 | 0.001 | 0.687 | 42.98 | 48.0 | 0.158 / 0.621 |
| `ws5_val_llada_c11_tfull` | 0.762 | 0.696 | 0.112 | **0.072** | 1.870 (15) | 0.156 | 0.025 | 0.033 | 0.702 | 7.08 | 96.0 | 0.117 / 0.592 |
| `ws5_val_llada_c11_thalf` | 0.838 | 0.764 | 0.122 | **0.096** | 2.000 (17) | 0.225 | 0.069 | 0.027 | 0.703 | 9.93 | 48.0 | 0.117 / 0.508 |
| `ws5_val_llada_const05_tfull` | 0.656 | 0.487 | 0.145 | **0.051** | 2.090 (15) | 0.000 | 0.006 | 0.051 | 0.705 | 4.56 | 96.0 | 0.185 / 0.567 |
| `ws5_val_llada_daedal` | 0.787 | 0.729 | 0.125 | **0.090** | 2.033 (17) | 0.350 | 0.087 | 0.012 | 0.659 | 15.44 | 43.6 | 0.160 / 0.625 |
| `ws5_val_llada_ltr_thalf` | 0.700 | 0.534 | 0.185 | **0.106** | 2.351 (14) | 0.169 | 0.125 | 0.107 | 0.680 | 18.23 | 48.0 | 0.154 / 0.465 |
| `ws5_val_llada_on_on_thalf` | 0.731 | 0.575 | 0.151 | **0.072** | 2.168 (16) | 0.000 | 0.006 | 0.044 | 0.705 | 5.53 | 48.0 | 0.179 / 0.471 |
| `ws5_val_llama_ar_t10` *(Ref)* | **0.981** | **0.964** | 0.181 | **0.178** | 2.311 (20) | 0.081 | **0.000** | **0.005** | 0.663 | **6.77** | — | **0.279 / 0.506** |

**Key `val_unseen` Paired Contrasts (`p_holm`, Prompt-Level):**
- `Dream C11 (T=L/2)` vs `Qwen-AR`: `SymClean%` `0.787 -> 0.988` (`p_holm=0.0312`), `Rep4%` `0.070 -> 0.002` (`p_holm=0.0066`), `Short<12w` `0.438 -> 0.150` (`p_holm=0.0048`), `CovQA NormRecall` `0.123 -> 0.210` (`p_holm=0.0880`); at `T=L`, `Dream C11` vs `Qwen-AR`: `CovQA NormRecall` `0.104 -> 0.210` (`p_holm=0.0432`), `SymClean%` `0.806 -> 0.988` (`p_holm=0.0056`), `Rep4%` `0.062 -> 0.002` (`p_holm=0.0026`).
- `LLaDA C11 (T=L/2)` vs `LLaDA C00`: `Short<12w` `0.681 -> 0.225` (`p_holm=0.0066`), yet **`Rep4%` increases `0.001 -> 0.027` (`p_holm=0.0100`)**.
- `LLaDA C11 (T=L)` vs `Llama-AR`: `SymValidPair` `0.072 -> 0.178` (`p_holm < 0.0002`, `0/5000` MC permutations), `CondDissim (n_common=18)` `0.112 -> 0.193` (`p_holm=0.0208`), `CovQA NormRecall` `0.117 -> 0.279` (`p_holm=0.0112`; `0.0260` at `T=L/2`).
- **BGE-M3 Synthetic Factual-Flip Counterexample (`1` prompt × `4` responses):** `paraphrase_good = 0.6861`, `off_topic = 0.3330`, `topic_echo_false = 0.8173`, `numeric_entity_flip = 0.6787` — illustrating as a counterexample why cosine `Align` (`0.64–0.70`) detects off-topic responses yet fails to flag factual flips or topical echoes, so `CovQA` and `Short-Suite` verification remain necessary.

### 2.1. Verified `CovQA` (`val_unseen`, `20q × K=8 = 160` draws) Yield vs. Distinct Answer-Group Coverage

Inspecting predictions and final token trajectories directly exposes **two distinct mechanisms behind answer-group homogenization** (`Distinct groups` sums unique ground-truth answer groups matched per question across `K=8` draws):

| Run (`val_unseen`, 20 CovQA) | Empty / 160 (`eos@pos0`) | Matched Draws / 160 | Distinct Answer Groups | `NormRecall@8` | Observed Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Dream DAEDAL` *(same weights)* | `0` (`0`) | `107` | **`34`** | `0.223` | Same-weight maximum breadth (`34`), yet retains `45%` `<12w` open outputs |
| `Dream ON+ON (T=L/2)` *(same weights)* | `0` (`0`) | `92` | **`34`** | `0.223` | Same-weight max (`34`), yet destroys `short_suite` (`0.115`) & repeats (`0.058`) |
| `Dream const05 (T=L)` *(same weights)* | `0` (`0`) | `96` | **`33`** | `0.227` | High CovQA breadth (`33`), yet breaks `short_suite` (`0.141`) & repeats (`0.070`) |
| `Dream Explicit LTR (T=L/2)` | `0` (`0`) | `105` | `29` | `0.192` | Preserves CovQA, fails repetition (`0.059`) & PPL (`35.24`) |
| `Dream C00 (T=L/2)` | `0` (`0`) | `94` | `25` | `0.167` | Low early-stop yield loss on `CovQA`; moderate group spread |
| `Dream C11 (T=L/2)` | **`41` (`41`)** | `69` | `18` | `0.123` | **`41/160` empty outputs (`151643` at pos 0)** reduce usable draws |
| `Dream C11 (T=L)` | **`50` (`49`)** | `67` | `15` | `0.104` | **`50/160` empty outputs (`49` at pos 0)** (`Dream C01 fm4`: `64/80` empty!) |
| `Qwen-AR (T=1.0)` | `0` (`0`) | `105` | `32` | `0.210` | Reference AR yield and answer breadth |
| `LLaDA const05 (T=L)` *(same weights)* | `0` (`0`) | `96` | **`28`** | `0.185` | **Same-weight maximum (`28` vs `17` `+65%`)**, yet destroys `short_suite` (`0.005`) |
| `LLaDA ON+ON (T=L/2)` *(same weights)* | `0` (`0`) | `89` | **`27`** | `0.179` | Same-weight ceiling (`27`), yet destroys `short_suite` (`0.005`) |
| `LLaDA DAEDAL` | `0` (`0`) | `102` | `24` | `0.160` | Intermediate breadth at same weights |
| `LLaDA Explicit LTR (T=L/2)` | `0` (`0`) | `74` | `23` | `0.154` | Lower hits yet broader groups than `C11` (`Rep4=0.107`) |
| `LLaDA C00 (T=L/2)` | `0` (`0`) | `99` | `22` | `0.158` | Zero empty draws, still concentrated across groups |
| `LLaDA C11 (T=L/2)` | **`0` (`0`)** | **`84`** | **`17`** | `0.117` | **High valid yield (`84/160` matches, `0` empty), concentrated into `17` groups (`H2`)** |
| `LLaDA C11 (T=L)` | **`0` (`0`)** | **`97`** | **`17`** | `0.117` | **Exceeds `Llama-AR` total hits (`97` vs `85`), still trapped at `17` vs `28` (same-weight) / `43` (AR)** |
| `Llama-AR (T=1.0)` | `0` (`0`) | **`85`** | **`43`** | `0.279` | Reference breadth across distinct answer groups |

> **Pre-Training Ceiling Note (`pilot 30q` `Base` vs. `Instruct`, `results/phase_a_bf16/all_runs/`):** Because `Llama-3.1-8B-Base` spans `77` distinct `CovQA` groups (`177` hits) vs. `46` (`154` hits) for `LLaDA-8B-Base` (and `Dream-Base` spans `41` vs. `Qwen-Base` `55`), pre-training explains part of the cross-family ceiling (`43` vs `28`). Crucially, however, within **identical `Instruct` weights**, `LLaDA C11` loses `39%` of its reachable groups (`28 -> 17`) and `Dream C11` loses `47%–56%` (`34 -> 15–18`). All four `Base` checkpoints are queued on `val_unseen` in `Step B0` to complete this separation cleanly.

---

## 3. Expanded Short-Answer Constraint Suite (`24q`, `K=8`)

| Run | `Compliance [95% CI]` | `Overshoot` | `MeanWords` | `Rep4%` | `MeanNFE` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ws5_short_qwen_ar_t10` | **0.995** [0.984, 1.000] | 0.005 | 8.0 | 0.000 | — |
| `ws5_short_dream_c00_thalf` | **0.917** [0.792, 1.000] | 0.042 | 6.1 | 0.000 | 64.0 |
| `ws5_short_dream_daedal` | **0.911** [0.797, 1.000] | 0.057 | 6.5 | 0.000 | 18.7 |
| **`ws5_short_dream_c11_thalf`** | **0.604** [0.422, 0.771] | **0.339** | 19.7 | 0.026 | 64.0 |
| `ws5_short_dream_const05_tfull` | **0.141** [0.083, 0.208] | 0.854 | 69.5 | 0.190 | 128.0 |
| `ws5_short_dream_on_on_thalf` | **0.115** [0.062, 0.177] | 0.880 | 73.1 | 0.194 | 64.0 |
| `ws5_short_llada_c00_thalf` | **1.000** [1.000, 1.000] | 0.000 | 7.2 | 0.000 | 64.0 |
| `ws5_short_llada_daedal` | **0.974** [0.932, 1.000] | 0.026 | 8.5 | 0.000 | 19.6 |
| `ws5_short_llada_c11_thalf` | **0.865** [0.745, 0.958] | 0.135 | 10.9 | 0.003 | 64.0 |
| `ws5_short_llama_ar_t10` | **0.865** [0.745, 0.964] | 0.120 | 10.9 | 0.000 | — |
| `ws5_short_llada_const05_tfull` | **0.005** [0.000, 0.016] | 0.990 | 81.1 | 0.129 | 128.0 |
| `ws5_short_llada_on_on_thalf` | **0.005** [0.000, 0.016] | 0.984 | 81.3 | 0.121 | 64.0 |

**Qualitative Failure Signatures:**
- On `short_num_01` (`"How many days are in a standard leap year? Answer concisely with the number."`): `C00`, `DAEDAL`, and `AR` output `'366'`; `Dream ON+ON` rambles into degenerate token repetition (`"A standard leap year has 366 days. In particular, the days are distributed as 0, 29, 71, 32, 6..."`); `LLaDA ON+ON` outputs factual drift + self-contradiction (`"A standard leap year has 365 days. However, a leap year has a additional day..."`).
- On `short_list_01` (`"List exactly 3 primary colors..."`): `LLaDA ON+ON` loops `- Red / - Yellow / - Blue / - Red / - Yellow...`; `Dream ON+ON` appends verbose meta-commentary (`Overshoot`).

---

## 4. `WS-3` Native `BF16` Bidirectional Causal Intervention (`15` `val_unseen` Prompts Both Models)

Upgraded from `5` `NF4` prompts (`Dream`-only) to **`15` `val_unseen` prompts** in **`Native BF16`** on BOTH **`Dream-7B-Inst`** ([WS3_DREAM_BF16.md](../../results/phase_a5_ws5/ws5_ws3_bf16/WS3_DREAM_BF16.md)) and **`LLaDA-8B-Inst`** ([WS3_LLADA_BF16.md](../../results/phase_a5_ws5/ws5_ws3_bf16/WS3_LLADA_BF16.md)), selecting matched early EOS-candidate states on `entropy` trajectories with lexical non-punctuation Branch C tokens and `4` continuation rollouts per prompt:

- **Forked Prompts:** `15 / 15` on **Dream-7B-Inst**, `15 / 15` on **LLaDA-8B-Inst** *(note: sample counts shrink in distant suffix bins, down to `n=5` prompts on LLaDA Suffix `>64`)*.
- **Step-1 Bidirectional EOS Sensitivity (`A = force EOS`, `B = original`, `C = lexical non-EOS`):**

| Distance Bucket from $i^*$ | Dream Prefix `j < i*` `A-B` / `A-C` | Dream Suffix `j > i*` `A-B` / `A-C` | LLaDA Prefix `j < i*` `A-B` / `A-C` | LLaDA Suffix `j > i*` `A-B` / `A-C` |
| :--- | :---: | :---: | :---: | :---: |
| **`1–4` tokens** | `+0.522` / `+0.772` | `+0.563` / `+0.895` | `+0.224` / `+0.606` | `+0.274` / `+0.929` |
| **`5–16` tokens** | `+0.329` / `+0.450` | `+0.429` / `+0.638` | `+0.147` / `+0.320` | `+0.248` / `+0.534` |
| **`17–64` tokens** | `+0.171` / `+0.236` | `+0.316` / `+0.433` | `+0.050` / `+0.108` | `+0.131` / `+0.283` |
| **`>64` tokens** | `+0.023` / `+0.032` | `+0.140` / `+0.126` | `+0.001` / `+0.005` | `+0.055` / `+0.121` |

This establishes local bidirectional causal EOS propagation in native `BF16` across both architectures: effects are strongest at nearby bins (`1–4`, `5–16` tokens) and decay smoothly with distance (near zero at LLaDA prefix `>64`: `+0.0008 [-0.0003, +0.0023]`).

- **Continuation Rollouts (`aggregate_continuation`, `n=60` per branch; why EOS intervention alone is insufficient):**

| Model & Branch (`A = commit EOS`, `C = commit lexical token`) | `Mean ActLen` | `Short<12w` | `SymSubstantive` | `PunctCutoff (prose)` | `Mean Rep4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dream A (commit EOS)` -> `Dream C (lexical)` | `15.5 -> 76.2` | `0.667 -> 0.000` | `0.767 -> 1.000` | `0.000 -> 0.283` | `0.0009 -> 0.0164` |
| `LLaDA A (commit EOS)` -> `LLaDA C (lexical)` | `35.0 -> 92.0` | `0.550 -> 0.000` | `0.933 -> 1.000` | `0.067 -> 0.500` | `0.0044 -> 0.0473` |

Replacing `A` with `C` at the matched fork state removes `<12`-word stops (`0.667/0.550 -> 0.000`), yet leaves higher `PunctCutoff` flags (in part reflecting `128`-token budget caps) and increases `mean_rep4` on LLaDA (`0.0044 -> 0.0473`) — showing that fixing EOS commitment alone does not guarantee clean completion or answer diversity.

---

## 5. Exact Implications for Phase B (Diagnostic-First Pilot Under `State 4`)

`WS-5` triggers the `State 4` gate to run a **bounded Phase B mechanism pilot** (see [PROBLEM_SCOPE_V3.2.md](PROBLEM_SCOPE_V3.2.md) and [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)):
1. **Hard vs. soft prompt-agnostic EOS suppression:** Hard suppression (`ON+ON`, `const05`) collapses `short_suite` compliance (`0.005–0.141`), while the promoted combined baseline **`C11 (EOSER + TAPS)`** still violates `mean_rep4 < 0.02` on Dream (`0.062–0.070`), drops Dream `short_suite` compliance (`0.604`), loses `CovQA NormRecall@8` vs AR on both models (`0.104–0.123` vs `0.210`; `0.117` vs `0.279`), and leaves LLaDA spanning only `17` distinct answer groups vs `43` for `Llama-AR`.
2. **Stand-alone `C10 (EOSER)` must be filled first (Step B0):** Before attributing losses separately to `EOSER` vs `TAPS` on Stage 2 (`val_unseen` & `short_suite`), run stand-alone `C10` on both validation suites (`T=L/2` + `T=L`).
3. **Why both `H1` termination control and `H2` order exploration must be tested separately (Step B1–B2):** Empty pos-0 `<eos>` draws explain `Dream C11` yield loss (`41–50/160` empty), whereas **`LLaDA C11` has `0/160` empty draws and `84–97/160` valid hits yet still covers only `17` groups**. Thus Phase B tests a minimal `2×2` design at `T=L/2` (`TAPS=off`): `{Time-only EOS (C10) vs State-dependent EOS} × {Deterministic vs Stochastic Order}`, paired with a within-step shuffled-state control at fixed step $t$ and matched-hit distinct-group analysis. Held-out confirmation (`test_unseen` `95 CovQA + 50 InfChat` + Blind Dual-Annotator Set-Level Human Audit) proceeds regardless of the controller outcome.

---

## 6. Compute & Billing Verification

- `tdphuc-work`: `$13.33` ephemeral (`$0.00` billed; free credits remaining)
- `no1ceboy`: `$16.71` ephemeral (`$0.00` billed; free credits remaining)
- `phuclk30`: `$9.60` ephemeral (`$0.00` billed; free credits remaining)
- Machine-readable outputs: [ws5_complete_report.json](../../results/phase_a5_ws5/ws5_complete_report.json), [WS5_COMPLETE_REPORT.md](../../results/phase_a5_ws5/WS5_COMPLETE_REPORT.md), [ws5_eval.json](../../results/phase_a5_ws5/ws5_eval.json).
