# Lộ trình nghiên cứu · 16/12/2026

[Manuscript](../v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.3_DRAFT.md) · [Giao thức hiện hành](../v3.4.3_sw_vcd_acl2027/03_EXPERIMENTAL_PROTOCOL.md)

| Mốc | Trạng thái và điều kiện tiếp theo |
|---|---|
| Phase I | Giữ kết quả gốc. Đã tổng hợp theo RQ và tính lại B1-A. Cần kiểm tra replay đồng nhất top-p trước khi quy riêng độ lớn cho lọc token. |
| F0–F1 | Sàng lọc dev, hiệu chỉnh đối chứng, báo cáo tần suất kích hoạt. Chỉ chọn một cấu hình trước F3. |
| F2 | Đã có fixed pair và policy fork, kiểm thử CPU. Cần pilot thật và kiểm tra trạng thái đủ điều kiện, nhãn và bất định. |
| F3 | Hai seed mới trên validation. Bổ sung risk-only và Q_ctrl riêng. Tách quyết định thay phương pháp khỏi kết luận về cơ chế. |
| Phase C | Giữ M3 RAC(3,18) theo freeze II-E. Chưa mở test trong đợt cập nhật này. |
| Paper | Thay phần prospective bằng kết quả thực tế kể cả kết quả âm. Chỉ nêu phục hồi ở phạm vi được dữ liệu hỗ trợ. |

---

## Lưu trữ · Kế hoạch v3.2, đã được thay thế


> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Last Updated:** `2026-12-02` *(Post-WS-5 & GPT-6.2-Astra V3.2 Review — `State 4` Authorized Bounded Pilot)*
> **Governing Docs:** [PROBLEM_SCOPE_V3.2.md](PROBLEM_SCOPE_V3.2.md) | [PHASE_A5_WS5_REPORT.md](PHASE_A5_WS5_REPORT.md) | [CODEX_GPT62_ASTRA_REVIEW_V32.md](CODEX_GPT62_ASTRA_REVIEW_V32.md) | [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md) | [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)

---

## 1. Completed Evidence and Open Question

All Phase A.5 / A.5+ / `WS-5` / `WS-3 BF16` runs have completed cleanly (`$0.00` Modal billed cost; `>$13` free credit left per account across `tdphuc-work`, `no1ceboy`, `phuclk30`):
- **Core Empirical Truth (`BF16`, `K=8`, Symmetric Rules):** With checkpoint weights fixed, changing the decoding rule changes observed valid diversity and answer-group coverage. The magnitude and form of the change vary by checkpoint, task, and budget:
  - On `Dream-7B-Inst` (`val_unseen`, `C11 EOSER+TAPS`), `mean_rep4` breaches `< 0.02` (`0.062 [0.032, 0.098]` at `T=L`, `0.070 [0.033, 0.115]` at `T=L/2`), `short_suite` compliance drops to `0.604 [0.422, 0.771]` vs `Qwen-AR 0.995`, and `41–50/160` `CovQA` draws emit empty pos-0 `<eos>` (`151643`) outputs (`NormRecall 0.104–0.123` vs `0.210`).
  - On `LLaDA-8B-Inst` (`val_unseen`, `C11`), `0/160` `CovQA` draws are empty and total valid hits match or exceed `Llama-AR` (`84/160` at `T=L/2`, `97/160` at `T=L` vs `85/160` AR; `short_suite = 0.865`), yet repeated draws span only **`17` distinct answer groups** vs **`43`** for `Llama-AR` (`InfChat CondDissim 0.112 vs 0.193`, `n=18`, `p_Holm=0.0208`).
- **Open Question for Phase B:** Whether termination control changes usable-answer yield (`H1` / Dream) and whether non-corrupting commitment-order exploration broadens coverage among matched answers (`H2` / LLaDA) without sacrificing short-prompt compliance or repetition.

---

## 2. Locked Estimands, Comparators and Gate B Margins (`V3.2`)

- **Primary Outcome (InfChat):** Per-prompt `SymValidPair` ($D_q = F_q d_q$ averaged over all prompts), evaluated at locked primary budget **`T = L/2`** (`64` InfChat / `32` CovQA), with `T = L` and both checkpoints (`Dream-7B-Inst`, `LLaDA-8B-Inst`) reported separately. One-sided 95% lower bootstrap CI bound of `(candidate - C10)` must be **`> 0`** to claim a method improvement (`AR` reported as descriptive reference).
- **`CovQA` Coverage Non-Inferiority vs. Matched AR (Same Prompt & Split):** Let $\Delta = \mathrm{NR@8}_{\text{candidate}} - \mathrm{NR@8}_{\text{AR}}$ with $\min(8, G_q)$ denominators. Pass iff the one-sided 95% lower CI bound of $\Delta$ exceeds **`-0.025`** ($\delta_{\rm cov} = 0.025$), reported alongside matched-hit distinct answer-group counts and `C00`/`C10` deltas.
- **Mandatory Quality Constraints (Prompt-Level 95% CI Wholly on Passing Side; Crossing CI = *Inconclusive*):**
  - `mean_rep4 < 0.02`, `SpuriousRefusal <= 0.05`, `SymClean% >= 0.85`, and `Short-Answer Compliance >= 0.85` *(must verify on a newly pre-locked short-prompt test set for any held-out short-compliance claim)*.
- **Diagnostic Guardrails (No Hard Gate Threshold):** `EarlyPunctCut (prose)` *(Qwen-AR itself scores `0.094`)*, `Distinct-2`, `Prompt-Macro GeoPPL`, `BGE-M3` `Align`, and run-average NFE / wall-clock latency.
- **Split Discipline:** `val_unseen` (`40q`) and `short_suite` (`24q`) have been observed in `WS-5` and govern pilot decisions only; lock final controller, comparators, margins, missing/common-support rules, and human-audit rubric **before touching `test_unseen` (`145q`)**.

---

## 3. Phase B — Minimal Mechanism & State-Ablation Pilot (`Option A`, Est. `~$3 – $6`)

WS-5 is complete. Phase B runs strictly in three lean steps (`TAPS = off`, shared `maskgit_plus` / `low_confidence` base, `K=8`, `seed=42`, matched NFE):
1. **Step B0 — Fill Stand-Alone `C10 (EOSER)` & Parameter-Matched `Base` Validation Anchors (`~$1.0 – $1.2`):**
   - Run `ws5_val_{dream,llada}_c10_thalf`, `ws5_val_{dream,llada}_c10_tfull`, and `ws5_short_{dream,llada}_c10_thalf` (`6` Modal runs total) to separate stand-alone `EOSER` from `EOSER+TAPS` (`C11`) on `val_unseen` and `short_suite`.
   - Run the four parameter-matched `Base` baselines (`Dream-7B-Base` `entropy`, `LLaDA-8B-Base` `entropy`, `Qwen2.5-7B-Base` `AR T=1.0`, `Llama-3.1-8B-Base` `AR T=1.0`) on `val_unseen` (`40q`, `4` fast runs `~4m` total) to anchor pre-training vs. decoding losses on the exact validation split.
2. **Step B1 — Minimal `2×2` Mechanism Pilot (`T = L/2` Primary, Both Checkpoints, `~$2 – $4`):**
   - **Factor 1 (`Termination`):** Time-only `EOSER` (`C10`) vs. one **unified state-dependent stop rule** using existing forward-pass left-prefix/canvas uncertainty *(zero dataset flags, prompt heuristics, or verifier signals)*. Include a **within-step shuffled-state control** at identical denoising step $t$ (plus length/unmasked-fraction stratification) to prove decisions depend meaningfully on prefix state rather than time/length proxies, and compare against `RPD` if prefix uncertainty is the active gating mechanism.
   - **Factor 2 (`Commitment Order`):** Deterministic top-k vs. locked `alg_temp` order stochasticity (`WS-1`), reporting **matched-hit distinct-group counts** (`CovQA` at matched valid hits on common support) alongside `NormRecall@8` and `mean_rep4` to separate yield expansion from mode broadening (`17 -> ?` groups).
3. **Step B2 — `T = L` Robustness Check:** Run the winning mechanism/ablation cell at `T = L` (`InfChat 128`, `CovQA 64`) on `val_unseen` to verify whether gains hold across both budgets.

---

## 4. Go / Stop Decision Between Phase B and Phase C

> *Phase B tests whether termination control changes usable-answer yield and whether commitment-order exploration broadens coverage among matched answers. Held-out confirmation of the diagnostic findings proceeds regardless of the intervention outcome.*

- **Escalate to *"Diagnosis + Minimal Principled Fix"* (Method Claim):** Only if each factor (`Termination` & `Order`) shows separate mechanistic value, the combined candidate passes all locked `V3.2` Gate B criteria (superiority vs `C10`, `CovQA` non-inferiority `> -0.025` vs `AR`, all quality CIs passing, state-shuffle ablation non-null), and Phase C human audit confirms gains in distinct valid ideas.
- **Stop Controller Claim (Keep Diagnostic Paper):** If evidence remains inconclusive, state-shuffled controls match the controller, or any quality constraint fails — proceed directly to **Phase C** to publish a clean ACL 2027 Special Theme empirical diagnosis + recovery-condition study without forcing an algorithm.

---

## 5. Phase C — Held-Out Evaluation (`test_unseen`) & Blind Set-Level Human Audit (`~$15 – $25`)

1. **Held-Out Primary Confirmatory Table (`test_unseen`: `95 CovQA + 50 InfChat = 145q`):**
   - Run locked comparators (`Dream/LLaDA/Qwen/Llama Base` + `Instruct` baselines: `AR`, `C00`, `C10`, `DAEDAL`, `Semi-AR`, `ReMDM-cap`, and Phase B controller if promoted) in `Native BF16` + `Mistral-7B-v0.3` PPL across `3` Modal accounts.
   - **Strictly report `test_unseen` (`145q`) separately** as the primary confirmatory benchmark; full `445q` (including `dev_touched` `PopQA 200q` / `fm4_30`) is reported only as an aggregate appendix summary.
   - If making any held-out short-compliance claim, run a newly pre-locked out-of-sample short-prompt slice.
2. **Priority Deliverable — Blind Dual-Annotator Set-Level Human Audit (`n = 120 – 150` draws + `K=8` sets):**
   - Two blind annotators independently score:
     1. Response-level completion, relevance, constraint adherence, and factual errors (`{Complete Substantive, Premature Cutoff, Spurious Refusal, Degenerate Loop/Junk}`),
     2. Fluency / coherence (`1–5` Likert, correlated against `Prompt-Macro GeoPPL`),
     3. **Set-level distinct valid ideas/answers across all `K=8` samples** — answering ACL Special Theme's central question of whether embedding-measured differences deliver more genuinely distinct, correct, useful answers to readers.
   - Report **Krippendorff's $\alpha$**, automated-vs-human confusion matrices, and Spearman correlation with `SymValidPair`.

---

## 6. Phase D — ACL 2027 Manuscript & Artifact Release

- **Outline (8 Pages + Appendix):**
  1. **Intro:** *Which Answers Remain Reachable?* (`97/84 -> 17 vs 85 -> 43` `CovQA` headline result within ACL 2027 Special Theme).
  2. **Symmetric Measurement Protocol & Claim Boundaries:** Yield (`H1`) × Within-Valid Concentration (`H2`), `CovQA` distinct groups, `Short Suite`, `Splits` (`test_unseen` isolation).
  3. **Empirical Diagnosis Across Checkpoints & 2025–2026 Samplers:** `H1/H2` disentanglement, `EOSER × TAPS` (`WS-5`), `DAEDAL`, `TPP/EGI`, `Explicit LTR`, and cost–quality frontier.
  4. **Causal Mechanisms & Phase B Test:** `WS-3 BF16` bidirectional step-1 sensitivity + rollouts, `WS-1` order exploration, and bounded `2×2` termination/order ablation (only upgraded to method if Gate B + human audit pass).
  5. **Held-Out Confirmation (`test_unseen` `145q`) & Set-Level Human Audit.**
  6. **Related Work ([LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md)), Limitations & Release Checklist** (`requirements.txt`, pinned HF SHAs, `data/frozen` SHA-256 verification, zero local paths, `pytest` green).

---

## Appendix — Historical Phase A.5 / Baseline Inventory & Billing Log

- Completed Phase A.5 (`35` `BF16` + `24` factorial/canvas runs) & negative controls (`PopQA FM-3` `R-THR ~ 1.0`, legacy `fp16 NaN` post-mortem, `WS-2d` noise-timing controls): archived in [PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md) and [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md).
- Modal Billing after `WS-5` (`2026-12-02`): `tdphuc-work` `$13.33/$30`, `no1ceboy` `$16.71/$30`, `phuclk30` `$9.60/$30` (`$0.00` billed across all 3 accounts).
