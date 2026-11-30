# Phase A Experiment Cards & Decision Gates (R0–R7)

> **Purpose:** Lock every diagnostic experiment needed to finalize the **Problem Scope** and **Paper-Ready Analysis (Sections 1–4 of ACL 2027)** *before* designing or tuning **PA-AMR (Phase B)**.
> **Governing Specs:** [PROBLEM_SCOPE_V2.md](file:///home/tuantb/diffusion_collapse/docs/PROBLEM_SCOPE_V2.md) | [r6_protocol.yaml](file:///home/tuantb/diffusion_collapse/configs/r6_protocol.yaml)
> **Rule:** One primary question, one locked primary metric, one pre-committed decision rule per card. Never promote to an expensive rung when a cheaper gate is red.

---

## 1. Master Feedback Ladder for Phase A (Diagnostic Suite)

| Rung | Wave | What It Verifies | Required Green Artifact | Compute Cost |
| :--- | :--- | :--- | :--- | :--- |
| **R0** | Done | Problem Scope v2, Protocol YAML, Experiment Cards, Implementation Plan | `PROBLEM_SCOPE_V2.md`, `r6_protocol.yaml`, `PHASE_A_EXPERIMENT_CARDS.md`, `PHASE_A_IMPLEMENTATION_PLAN.md` | 0 GPU-h |
| **R1** | Wave A0 | Imports, YAML parsing, dynamic `stop_token_ids`/`shift_logits`, unit tests for metrics + samplers | `pytest -q` all passing (0 failures) | < 1 min CPU |
| **R2** | Wave A0 | 1-batch forward pass + shapes/dtypes/VRAM on `LLaDA-8B`, `Llama-3.1-8B`, `Dream-7B (semi_ar_b32)`, `Mistral-7B-v0.3` | Finite logits, exact mask/stop IDs, VRAM `<= 12.5 GB` on T4 | ~5 min GPU |
| **R3** | Wave A0 | Qualitative trajectory sanity on 2 questions (`LLaDA-8B` global vs `semi_ar_b32`, `Dream` `semi_ar_b32`, LEM finite $\Delta C$) | Coherent text, valid `tau_matrix` (`1..T`), `act_len > 0` | ~10 min GPU |
| **R4** | Wave A0 | Real launcher `smoke10` + atomic resume check on `LLaDA-8B`, `Llama-3.1-8B`, `Mistral-7B-v0.3` PPL | Exit 0, JSONL + `.npz` written, second resume skips completed IDs | ~0.3 GPU-h T4 |
| **R5+** | Wave A1 | **Extended R5 Pilot:** Confounder controls (`Mistral` PPL, `unified_fewshot`, `AR temp sweep`, `Dream semi_ar_b32`) + **`LLaDA-8B` vs `Llama-3.1-8B` Gate** | `results/phase_a_r5/PHASE_A_R5_DECISION_MEMO.md` (Locks final Problem Scope & Thesis) | `~18–20 GPU-h` T4 |
| **R6-FM3** | Wave A2.1 | **Full PopQA (`200q`, `K=8`) FM-3 Study** on both `Dream-7B-Inst` and `LLaDA-8B-Inst` | `p < 0.01` (Holm-Bonferroni) on Head vs Tail asymmetry + LEM $\Delta C_{\text{wrong}}$ | `~7.6 GPU-h` T4 / `~2.5h` 3090 |
| **R6-Full** | Wave A2.2–A2.4 | **Full `445q` Paper-Ready Tables + `bf16` vs `nf4` Audit** (ideally executed on RTX 3090 `bf16`, resumable on T4) | Complete Main Tables 1–3, narrow 95% CIs, quantization rank-correlation $\rho \ge 0.90$ | `~45–50h` 3090 `bf16` (or staged T4+3090) |
| **R7-Diag** | Wave A3 | Qualitative error taxonomy (`n=120–150`, Krippendorff's $\alpha$) + Phase A Paper-Ready Diagnostic Report | `docs/PHASE_A_PAPER_READY_REPORT.md` -> **Unlocks Phase B (`PA-AMR`)** | Analysis only |

---

## 2. Atomic Experiment Cards (Phase A)

### Card A1-1: Unbiased Fluency Judge Stability (`Mistral-7B-v0.3` vs `Qwen2.5-7B-Inst`)
```text
Question:         Do the R5 fluency rankings (Dream vs Qwen; FM-4 Pareto order: entropy < origin << maskgit_plus/topk_margin) hold when scored by a neutral third-party Base LM (mistralai/Mistral-7B-v0.3) using Geometric-Mean PPL?
Hypothesis:       Switching from Qwen2.5-7B-Instruct arithmetic mean PPL to Mistral-7B-v0.3 Geometric-Mean PPL removes family bias and single-outlier variance while preserving the exact FM-4 fluency ranking (entropy < origin << maskgit_plus/topk_margin).
Baseline:         R5 legacy External PPL (Qwen2.5-7B-Instruct arithmetic mean) in results/r5_pilot/r5_eval_report.json.
Variant:          Re-score all 10 existing R5 prediction files with mistralai/Mistral-7B-v0.3 (GeoMean PPL, Median PPL, Mean NLL, TruncRate, Distinct-2).
Primary metric:   Geometric-Mean Mistral-7B-v0.3 PPL on INFINITY-CHAT100.
Success / Rule:   Kendall tau >= 0.80 vs R5 FM-4 ordering AND entropy < origin < maskgit_plus/topk_margin; adopt Mistral-7B-v0.3 permanently for all Phase A & B tables. If Dream-Inst vs Qwen-Inst fluency order flips, update Section 3 fluency claim accordingly.
Guardrails:       Distinct-2 and TruncRate (ActLen < 16) reported alongside PPL to catch repetitive or truncated false-low PPL; VRAM <= 12.5 GB on T4.
Data / split:     Existing R5 pilot predictions (INFINITY-CHAT100 n=30 main, n=10 fm4_30), zero regeneration needed.
Seeds:            Deterministic scoring (no sampling).
Budget:           <= 0.4 GPU-h on T4.
Start rung:       R4 (smoke10) -> R5 re-eval.
Exploratory-only: Arithmetic mean PPL (kept only for legacy comparison).
```

### Card A1-2: Prompt-Asymmetry Control on Open-Ended Homogenization (`INFINITY-CHAT100`)
```text
Question:         Does the Base -> Instruct semantic diversity drop (VS_0.5) and Dream-Inst > Qwen-Inst advantage on INFINITY-CHAT100 persist when Instruct uses the exact same unified_fewshot prompt as Base?
Hypothesis:       Removing chat_template shrinks the apparent Base -> Instruct ActLen gap, while both models still show a significant VS_0.5 drop and Dream-Inst retains higher VS_0.5 than Qwen-Inst.
Baseline:         R5 dream_base_entropy and qwen_base_ar (unified_fewshot) vs R5 Instruct runs (chat_template).
Variant:          Run dream_inst_entropy and qwen_inst_ar on INFINITY-CHAT100 pilot (n=30, K=8) with --open-prompt-mode unified_fewshot.
Primary metric:   Paired Delta VS_0.5 (Instruct_fewshot - Base_fewshot) and paired gap (Dream-Inst_fewshot - Qwen-Inst_fewshot).
Success / Rule:   If Dream-Inst_fewshot > Qwen-Inst_fewshot (p < 0.05), keep twin semantic-resistance claim under strict prompt control. If gap disappears (p >= 0.05), attribute R5 gap to chat_template interaction and report both regimes transparently.
Guardrails:       Mistral GeoMean PPL, ActLen, TruncRate.
Data / split:     INFINITY-CHAT100 pilot split (n=30, K=8, seed=42).
Seeds:            seed=42 (paired per-question ID).
Budget:           <= 1.6 GPU-h on T4 (~1.3h Dream-Inst + ~0.25h Qwen-Inst).
Start rung:       R5+.
Exploratory-only: Task-type breakdowns (creative_writing n=8, other n=20).
```

### Card A1-3: AR Temperature-Sweep Pareto Control (`Qwen-Inst` & `Llama-Inst`)
```text
Question:         Can simply raising AR sampling temperature (T_samp in {0.6, 0.8, 1.0}) match or beat dLLM's (Dream-Inst / LLaDA-Inst) diversity–fluency (VS_0.5 vs Mistral PPL) and coverage–precision (Norm Recall@8 vs Precision@8) Pareto point?
Hypothesis:       Raising AR temperature increases VS_0.5 and Recall@8, but degrades Mistral PPL and CovQA Precision@8 faster than dLLM (or reveals the exact temperature where AR matches dLLM at 6x lower latency).
Baseline:         Qwen2.5-7B-Instruct (T=0.6) & Dream-7B-Instruct (entropy, T=0.6); Llama-3.1-8B-Instruct (T=0.6) & LLaDA-8B-Instruct (T=0.6).
Variant:          Run AR Instruct models at T_samp = 0.8 and T_samp = 1.0 (identical top_p=0.95, unified_fewshot for QA + both prompt modes for Open).
Primary metric:   Pareto dominance on (VS_0.5, Mistral GeoMean PPL) and (CovQA Norm Recall@8, Precision@8).
Success / Rule:   Quantify exact Pareto gap. Pivot rule: if AR at T=0.8/1.0 strictly dominates BOTH Dream-Inst and LLaDA-Inst on diversity AND coverage at equal/better PPL, reframe Section 3 to state that default LTR-locked dLLM does not hold an absolute diversity lead over tuned AR—strengthening motivation for non-LTR PA-AMR.
Guardrails:       CovQA Precision@8, PopQA Head/Tail Acc, Distinct-2, wall-clock latency.
Data / split:     Pilot 100q (K=8) in Wave A1; Full 445q (K=8) in Wave A2.2.
Seeds:            seed=42.
Budget:           ~1.2 GPU-h per AR model on T4 (pilot 100q x 2 extra temps).
Start rung:       R5+ -> R6-Full.
Exploratory-only: Cross-model cosine similarity shifts across temperatures.
```

### Card A1-4: Cross-Architecture Generalization Gate (`LLaDA-8B` vs `Llama-3.1-8B` + `Semi-AR B=32`)
```text
Question:         Do the three core findings from Dream-7B (1: Twin Base->Inst behavior; 2: FM-4 Early EOS Backward Flood & Pareto frontier vs Semi-AR B=32; 3: FM-3 Asymmetric Tail Collapse & LEM Delta C_wrong > 0) generalize to a from-scratch dLLM (LLaDA-8B vs Llama-3.1-8B)?
Hypothesis:       (H1) Global low_confidence/maskgit_plus & topk_margin trigger severe Early EOS flood on LLaDA-8B-Inst as on Dream-7B-Inst; (H2) Semi-AR B=32 suppresses Early EOS flood on both dLLMs but elevates rho_LTR and compresses VS_0.5/Norm Recall@8 relative to origin; (H3) Step compression T=64->16 induces Asymmetric Tail Collapse and positive Delta C_wrong on LLaDA-8B-Inst.
Baseline:         Dream-7B vs Qwen2.5-7B R5 results; official LLaDA-8B-Inst Semi-AR B=32.
Variant:          (a) Dream-7B-Inst semi_ar_b32 on fm4_30; (b) Full R5 mirror for LLaDA-8B-Base, LLaDA-8B-Inst (semi_ar_b32 + global entropy), Llama-3.1-8B-Base, Llama-3.1-8B-Inst (T=0.6, 0.8, 1.0), LLaDA-Inst PopQA T=32/16 (+LEM, shift_logits=False), and LLaDA-Inst fm4_30 across all 5 regimes.
Primary metric:   Three locked checks: (1) Paired Base->Inst Delta Norm Recall@8 & VS_0.5 vs Llama-3.1; (2) Early EOS-Flood Rate & VS_0.5/PPL Pareto across 5 FM-4 regimes; (3) PopQA R-THR_step(16) & Delta C_wrong(16).
Success / Rule:   Gate decision before R6:
                  - Case 1 (Universal): LLaDA matches Dream on >= 2 of 3 axes -> claim universal dLLM inference-time collapse across AR-init & from-scratch architectures.
                  - Case 2 (Divergent): LLaDA diverges on Twin Base->Inst (e.g., stronger collapse) while matching FM-3/FM-4 -> frame as comparative study contrasting AR-init vs from-scratch post-training vs shared inference-time collapse.
Guardrails:       Peak VRAM <= 12.5 GB on T4; zero NaN/inf in trajectory or LEM; verified stop_token_ids=(126081, 126348).
Data / split:     Pilot 100q (Twin), PopQA pilot 40q (FM-3), fm4_30 (FM-4), K=8, seed=42.
Seeds:            seed=42.
Budget:           ~15–16 GPU-h total on T4 (1.0h Dream semi_ar_b32 + ~14.5h LLaDA/Llama suite).
Start rung:       R1–R4 (smoke10) -> R5+ Gate.
Exploratory-only: Absolute accuracy comparison between Qwen-7B and Llama-3.1-8B families.
```

### Card A2-1: FM-3 Full-Power Confirmation (`PopQA Full 200q`, `K=8`)
```text
Question:         Under parallel step compression (T=64 -> 32 -> 16), does long-tail factual accuracy (PopQA Tail, n=100) collapse significantly faster than popular factual accuracy (PopQA Head, n=100), accompanied by positive bidirectional hallucination confidence drift (Delta C_wrong > 0)?
Hypothesis:       At full statistical power (n=100 Head + 100 Tail, K=8), R-THR_step(16) < 0.70 (relative Tail drop significantly exceeds relative Head drop, Holm-Bonferroni p < 0.01) and mean Delta C_wrong(T=16) > Delta C_wrong(T=64) (p < 0.01) on BOTH Dream-7B-Inst and LLaDA-8B-Inst.
Baseline:         T = 64 (1 token/step) on PopQA-Stratified Full (200q, K=8).
Variant:          T = 32 (2 tokens/step) and T = 16 (4 tokens/step) with identical alg, temperature=0.6, top_p=0.95, and LEM enabled.
Primary metric:   Relative drop asymmetry (Tail rel. drop vs Head rel. drop; R-THR_step(16)) and LEM Delta C_wrong(T=16) vs Delta C_wrong(T=64).
Success / Rule:   Confirm FM-3 if Holm-Bonferroni adjusted p < 0.01 on Tail drop > Head drop (or R-THR_step(16) CI_high < 0.85) AND Delta C_wrong shifts significantly positive at T=16. Pivot rule: if Tail vs Head asymmetry is not significant (p >= 0.05) on both dLLMs, narrow FM-3 claim strictly to general factual degradation & bidirectional hallucination self-reinforcement.
Guardrails:       Hallucination rate (non-refusal), refusal rate, active token length, subword-fragmentation check.
Data / split:     PopQA-Stratified Full (n=200: 100 Head + 100 Tail, K=8, seed=42).
Seeds:            seed=42.
Budget:           ~7.6 GPU-h on T4 (T=32 + T=16 for both Dream & LLaDA; + ~8.5h if T=64 PopQA not yet cached from A2.2) OR ~5.0 GPU-h total on RTX 3090 bf16.
Start rung:       Promoted ONLY after Card A1-4 is Green.
Exploratory-only: Entity token-length bucket correlations (1-token vs >=3-token entities).
```

### Card A2-2 / A2-3 / A2-4: Paper-Ready Full `445q` Study & `bf16` Quantization Audit
```text
Question:         Do all Phase A diagnostic conclusions hold at Full benchmark scale (445q, K=8) and under native bfloat16 precision (RTX 3090) without 4-bit NF4 quantization artifacts?
Hypothesis:       (1) Full 445q yields narrow 95% CIs and Holm-Bonferroni p < 0.01 for all confirmed effects across both twin pairs; (2) Matched RTX 3090 bf16 vs T4 nf4 audit shows rank correlation rho >= 0.90 and zero directional reversals.
Baseline:         T4 4-bit NF4 R5+ & A2.1 results.
Variant:          (A2.4 Audit) Re-run matched pilot 100q + fm4_30 + PopQA T=16 on RTX 3090 in native bf16; (A2.2–A2.3 Full) Complete remaining Full 445q Twin Control + FM-4 5-regime Pareto tables (preferring RTX 3090 bf16 when available, or T4 nf4 backed by the A2.4 audit).
Primary metric:   (Audit) Spearman rank correlation across run-level metrics (Norm Recall@8, Tail Acc, VS_0.5, GeoMean PPL) and directional agreement on all primary contrasts; (Full) Main Tables 1–3 primary metrics with Holm-Bonferroni p-values.
Success / Rule:   Audit passes if rho >= 0.90 and 0/6 core directional claims flip. If a specific failure mode (e.g., Early EOS flood or Tail drop) attenuates materially in bf16, use native bf16 exclusively for the final paper tables.
Guardrails:       Peak VRAM <= 22.5 GB on RTX 3090 (bf16, batch_size_qa=4, batch_size_open=2); 100% question completion (445/445).
Data / split:     Full frozen datasets (CoverageQA 145 + in_105_core, PopQA 200, INFINITY-CHAT100 100), K=8, seed=42.
Seeds:            seed=42.
Budget:           Audit A2.4: ~5–6 GPU-h on RTX 3090. Full A2.2+A2.3: ~45 GPU-h on RTX 3090 bf16 (or staged overnight across T4+3090).
Start rung:       Promoted ONLY after Wave A1 (Cards A1-1..A1-4) locks the final thesis.
Exploratory-only: Per-category CoverageQA breakdowns (park n=5, instrument n=6) and per-task InfChat subcategories.
```

---

## 3. Phase A -> Phase B Handoff Checklist (Paper Scope Freeze Criteria)

We declare **Phase A (Problem Scope & Diagnostic Analysis) COMPLETE** and unlock **Phase B (PA-AMR Proposal & Evaluation)** once ALL 5 items below are checked:

- [ ] **C1 (Unbiased Eval):** `Mistral-7B-v0.3` GeoMean/Median PPL + `TruncRate` + `Distinct-2` active across all runs; zero Qwen-judge family bias.
- [ ] **C2 (Confounders Resolved):** `INFINITY-CHAT100` Instruct `unified_fewshot` control AND `AR Temp Sweep {0.6, 0.8, 1.0}` completed; exact dLLM-vs-AR Pareto position locked.
- [ ] **C3 (Cross-Architecture Verdict):** `LLaDA-8B` vs `Llama-3.1-8B` + `Semi-AR B=32` completed; final comparative thesis between AR-initialized (`Dream-7B`) and from-scratch (`LLaDA-8B`) dLLMs written into `PHASE_A_R5_DECISION_MEMO.md`.
- [ ] **C4 (FM-3 Statistical Proof):** `PopQA Full (200q)` confirms (or cleanly scopes) Asymmetric Tail Collapse & $\Delta C_{\text{wrong}}$ with Holm-Bonferroni $p < 0.01$.
- [ ] **C5 (Paper-Ready Path Locked):** Either Full `445q` runs + `bf16` audit are complete, OR Phase B PA-AMR pilot is gated cleanly before running a single consolidated `RTX 3090 bf16 Full 445q` sweep covering both Phase A and Phase B together.
