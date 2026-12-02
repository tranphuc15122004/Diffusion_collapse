# Phase A.5 Experiment Cards & Decision Gates (Numerical Validity & Scientific Revalidation)

> **Purpose:** Lock every minimal, high-discriminative diagnostic experiment required to revalidate Phase A after the Dream `fp16` `entropy` `NaN` audit, resolve Scenarios B vs C on native `bfloat16`, and establish clean mechanistic evidence before reopening Phase B or running Full `445q`.
> **Governing Spec:** [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md) | [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md) | [r6_protocol.yaml](../configs/r6_protocol.yaml)
> **Rule (`ml-experiment-design`):** One primary question, one locked metric, one pre-committed decision rule per card. Never promote to an expensive rung when a cheaper gate is red.

---

## 1. Phase A.5 Feedback Ladder (Stage 0 → Gate 4)

| Stage / Rung | Card(s) | What It Verifies | Required Green Artifact | Est. Wall-Clock & Compute |
| :--- | :---: | :--- | :--- | :--- |
| **Stage 0 (R1–R2)** | `A5-0` | FP32 sampler arithmetic (`logits.float()`), `p_raw` vs `p_sample`, true entity-span LEM, `Corpus GeoMean PPL`, DiD stats, deterministic resume seed, 8/8 numerical unit tests + T4 VRAM sanity | `pytest -q` 100% pass + T4 R2 smoke log (`VRAM <= 12.5 GB`, 0 NaNs) | `~1.5–2.5h` dev + `~10m` T4 (`$0`) |
| **Stage 1A (R5-BF16)** | `A5-1` | **35/35 GENERATED & DOWNLOADED** (`results/phase_a_bf16/all_runs/`); CPU readout & DiD done (Unified Scenario B locked); re-run `evaluate_run.py` with fixed `Corpus GeoMean PPL` + `VS_0.5` | `results/phase_a_bf16/phase_a_bf16_eval.json` & `phase_a5_bf16_stats.json` | `~20m` A100 eval (`~$0.8–$1.0`) |
| **Stage 1B (R4-Diag)** | `A5-2` | Compact `A1/A2/A3` disentanglement (`NF4+FP32` vs `BF16+FP32` vs `BF16+Explicit LTR`) on `10–20` fixed prompts (`K=8`) | `results/phase_a5/stage1_disentangle_eval.json` | `~20–30m` (`~0.3` A100-h + `~15m` T4, `~$0.8`) |
| **Stage 2 (R5-Causal)** | `A5-3`, `A5-4` | **Symmetric 2×2 Factorial** (`EOS Suppression × Position Stochasticity`, adding `(ON, ON)` on **both `entropy` & `maskgit+`** for **both `Dream-Inst` & `LLaDA-Inst`**) + **Decoupled Canvas `(L, T)`** on identical `n=15` prompts (`BF16+FP32`) | `results/phase_a5/stage2_factorial_canvas_eval.json` | `~45–60m` parallel on 2 Modal accounts (`~$2.5–$3.5`) |
| **Stage 3 (Dropped)** | `A5-5` | **FORMALLY DROPPED AT GATE 2A:** Native `BF16` `PopQA Full (200q)` refuted FM-3 on both `Dream` (`R-THR=0.990, p=0.874`) and `LLaDA` (`R-THR=1.092, p=0.746`). Archived as negative-control subsection (`$0` extra GPU). | `results/phase_a_bf16/all_runs/` (already complete) | `$0` (saved!) |
| **Gate 4 (Freeze)** | — | Synthesize clean `BF16+FP32` evidence, lock surviving insights, write `PHASE_A5_REVALIDATION_REPORT.md` & `PROBLEM_SCOPE_V3.md` → **Unlocks Phase B** | `docs/PHASE_A5_REVALIDATION_REPORT.md` & `docs/PROBLEM_SCOPE_V3.md` | `~1–1.5h` CPU (`$0`) |

---

## 2. Atomic Experiment Cards (Phase A.5)

### Card A5-0: Numerical Integrity, Measurement Standardization & Reproducibility Gate (Stage 0)
```text
Question:         Does upcasting Dream logits to float32 in logits_hook, standardizing LLaDA/Dream LEM on raw T=1.0 probabilities over true entity spans, fixing corpus-level GeoMean PPL, and anchoring resume seeds to item IDs eliminate all audited numerical and reproducibility defects without exceeding T4 VRAM limits?
Hypothesis:       Returning logits.float() eliminates 100% of fp16 entropy NaNs (12/12 -> 0/12), restores distribution-sensitive position ranking and alg_temp > 0 sampling on Dream, removes LLaDA's artificial temperature-mismatch offset in LEM, and makes interrupted-run resumption bit-identical in seeds.
Baseline:         Commit 69c3ecb (Dream fp16 logits_hook, LLaDA T=0.6 unmask_probs, 6-token LEM span, arithmetic-mean GeoMean PPL, pending-indexed resume seed).
Variant:          Stage 0 code patches in src/trajectory_logger.py, src/llada_sampler.py, src/metrics/{trajectory,fluency,stats}.py, scripts/{run_benchmark,evaluate_run,analyze_phase_a}.py, and tests/.
Primary metric:   8/8 Numerical Validity Checklist pass rate + T4 R2 peak VRAM.
Success / Rule:   100% pass (8/8 checks green across FP16/BF16/FP32, 0 NaNs/Infs in entropy & multinomial, resume seed exact match, T4 peak VRAM <= 12.5 GB). STOP and debug if any check fails.
Guardrails:       All legacy unit tests remain green; backward-compatible evaluation of existing results/phase_a_bf16/ directories; no modification to data/frozen/.
Data / split:     Synthetic unit-test tensors + 2-question T4 smoke check (smoke10).
Seeds:            Fixed seed=42 (anchored to all_items index / item["id"]).
Budget:           <= 0.2 GPU-h on local T4 + CPU unit tests.
Start rung:       R1 (CPU pytest) -> R2 (T4 1-batch VRAM & finite logits check).
Exploratory-only: Wall-clock overhead delta from casting logits to float32 on T4.
```

---

### Card A5-1: Consolidated Native `BF16` Audit of Existing 35 Modal Runs (Stage 1A)
```text
Question:         When all 35 native BF16 runs (Dream/Qwen + LLaDA/Llama-3.1 pilot 100q, FM-4 30q, PopQA Full 200q, Probes 1/3/4) are evaluated with corrected Corpus GeoMean PPL and paired Difference-in-Differences (DiD) tests, which Phase A claims survive and does Dream fall into Scenario B or Scenario C?
Hypothesis:       (H1) On LLaDA-Inst BF16, Early EOS Flood (TruncRate > 0.65) and Probe 1 Secondary 4-gram Repetition (> 10%) persist cleanly; (H2) On Dream-Inst BF16, AR-lock (rho_LTR=1.0) and PopQA entropy FM-3 collapse (-45.5%) disappear, while Dream maskgit+/topk_margin still suffer Early EOS Flood; (H3) True DiD tests (Delta_AR - Delta_dLLM) and AR Temp Sweep clarify whether any Twin Control advantage survives.
Baseline:         Legacy T4 NF4+fp16 Phase A numbers in docs/PHASE_A_FINAL_DIAGNOSTIC_REPORT.md.
Variant:          Existing Modal A100-40GB native BF16 outputs in results/phase_a_bf16/{acc1_dream_qwen,acc2_llada_llama,acc3_fm3_popqa_full} evaluated with fixed Corpus GeoMean PPL + DiD permutation tests.
Primary metric:   (1) Dream-Inst BF16 InfChat TruncRate, ActLen, rho_LTR, VS_0.5, Corpus GeoMean PPL across entropy / maskgit+ / topk_margin / semi_ar_b32 / origin; (2) Paired DiD p_holm on CovQA NormRecall@8 and InfChat VS_0.5 (dLLM vs AR); (3) PopQA Full R-THR_step(16) and Tail-vs-Head interaction p_holm.
Success / Rule:   Classification gate before Stage 2:
                  - Scenario B: Dream entropy is non-LTR (rho_LTR < 0.85) AND either Dream entropy or Dream confidence samplers (maskgit+/topk_margin) still exhibit severe Early EOS Flood (TruncRate >= 0.40) and/or repetition trap -> Focus paper on Inference-Time Greedy Commitment Collapse (FM-4) across both dLLMs; drop AR-lock narrative.
                  - Scenario C: Valid Dream entropy eliminates collapse cleanly across InfChat & PopQA AND outperforms LLaDA -> Narrow scope to confidence-greedy vs entropy commitment dynamics and investigate why LLaDA entropy fails where Dream entropy succeeds.
Guardrails:       Verify 100% file integrity across all 35 BF16 runs; report CovQA Precision@8 & PopQA Head alongside (VS_0.5, Corpus GeoMean PPL) so Pareto scope is never over-claimed; report refusal rate on ALL harmless InfChat prompts (not 4 cherry-picked IDs).
Data / split:     Existing frozen pilot (100q), fm4_30 (30q), PopQA Full (200q), K=8.
Seeds:            seed=42 (already generated on Modal).
Budget:           ~0.4 GPU-h on Modal A100-40GB for unified Mistral-7B-v0.3 bf16 PPL + BGE-M3 (~$1.0–$1.5).
Start rung:       Immediate (21/35 runs already on disk; sync remaining 14 runs from tdphuc-work first).
Exploratory-only: Comparing legacy LLaDA BF16 LEM delta_c (recorded before Stage 0 p_raw patch) against Dream LEM.
```

---

### Card A5-2: Precision, Sampler-Arithmetic & Explicit-LTR Disentanglement (Stage 1B)
```text
Question:         On Dream-7B (Base & Instruct), how much of the behavioral shift between legacy T4 NF4+fp16 and Modal BF16 comes from (i) fixing fp16 NaN -> FP32 sampler arithmetic (A0 vs A1), (ii) 4-bit weight quantization (A1 vs A2), and (iii) strict Left-to-Right unmasking order itself (A2 vs A3)?
Hypothesis:       (H1) A0 vs A1 accounts for virtually the entire rho_LTR=1.0 -> non-LTR shift and PopQA T=16 recovery; (H2) A1 vs A2 (NF4+FP32 vs BF16+FP32) yields high rank/directional agreement; (H3) A3 (Explicit LTR parallel decoding) reproduces the legacy T=16 subword-prefix fracture and acts as an explicit EOS shield relative to global confidence samplers.
Baseline:         A0 (legacy NF4+fp16 Dream entropy on disk) and A2 (BF16+FP32 Dream entropy).
Variant:          Three compact controlled runs on the exact same 10 InfChat + 10 PopQA-Tail prompts (K=8):
                  - A1: Dream-Inst NF4 weights + FP32 sampler arithmetic (logits.float()) on local T4.
                  - A2: Dream-Inst BF16 weights + FP32 sampler arithmetic (verifies BF16 7-bit mantissa vs FP32).
                  - A3: Dream-Inst BF16 weights + Explicit LTR unmasking policy (T=64/128 and PopQA T=16).
Primary metric:   rho_LTR, H_order_bits, EarlyEOS%, TruncRate, ActLen, VS_0.5 (InfChat) and Tail Acc / subword prefix truncation rate (PopQA T=16).
Success / Rule:   - If |A1 - A2| is small (no directional reversal, |Delta TruncRate| < 0.10, |Delta VS_0.5| < 0.25), T4 NF4+FP32 is validated for cheap local dev/debugging while final tables stay BF16+FP32.
                  - If A2 (BF16+FP32) matches acc1_dream_qwen (BF16 raw), existing 35 BF16 runs do not need regeneration for Dream entropy; if they diverge materially (> 0.15 VS_0.5 or > 0.10 TruncRate), re-run Dream entropy with FP32 sampler.
Guardrails:       Zero NaN/Inf in confidence vectors; peak VRAM <= 12.5 GB (T4) / <= 22.5 GB (A100).
Data / split:     Fixed fm4_30 slice (10 InfChat + 10 PopQA-Tail, K=8; identical IDs across A0..A3).
Seeds:            Fixed deterministic per-item seed=42 (post-Stage 0 patch).
Budget:           <= 0.35 GPU-h Modal A100 (~$0.80) + <= 0.4 GPU-h local T4 ($0).
Start rung:       Promoted immediately after Card A5-0 (Gate 1) is Green.
Exploratory-only: Dream-Base A1/A2/A3 spot check (5 prompts) if Instruct shows unexpected divergence.
```

---

### Card A5-3: FM-4 Symmetric 2×2 Factorial (`EOS Suppression × Position Stochasticity`) (Stage 2A — UPDATED POST-GATE 2A)
```text
Question:         Do Early EOS Suppression (eos_suppress_frac=0.35) and Position-Selection Stochasticity (alg_temp=1.0) interact synergistically to simultaneously eliminate Early EOS Flood/Truncation AND prevent the Secondary 4-gram Repetition Trap across BOTH `entropy` AND `maskgit_plus` on BOTH `Dream-7B-Instruct` and `LLaDA-8B-Instruct` in BF16+FP32?
Hypothesis:       In the 2×2 factorial design (EOS Suppress ∈ {OFF, ON} × alg_temp ∈ {0.0, 1.0}) — now triggered symmetrically on BOTH models & BOTH samplers because Gate 2A confirmed Dream-Inst `entropy` itself collapses (Trunc=0.808, Sub=0.192):
                  - (OFF, OFF): suffers Early EOS Flood (TruncRate 0.68–0.91, ActLen 13–36).
                  - (ON, OFF): cures TruncRate (~0.0) but triggers Secondary 4-gram Repetition Trap (4-gram rep 10.4%–23.0%, low Distinct-2).
                  - (OFF, ON): improves CovQA recall (0.275), Distinct-2 (0.63–0.68), and avoids repetition (0.3%–0.6%), but leaves TruncRate high (0.46–0.59).
                  - (ON, ON): breaks the tradeoff — achieves TruncRate < 0.05, 4-gram repeat < 3%, Distinct-2 >= 0.60, and VS_0.5 >= 3.8 without inflating NFE.
Baseline:         (OFF, OFF) baseline + single-factor cells (ON, OFF) and (OFF, ON) + Semi-AR Block (B=32), all in BF16+FP32.
Variant:          Add the missing cells to complete the full 2×2 grid on BOTH `entropy` AND `maskgit_plus` for BOTH `Dream-Inst` and `LLaDA-Inst` (`eos_suppress_frac=0.35` AND `alg_temp=1.0` for `ON+ON`, plus `Dream entropy eos35` and `Dream/LLaDA maskgit+ algtemp10`).
Primary metric:   Joint composite check on INFINITY-CHAT100: TruncRate, 4-gram Repeat Fraction, Distinct-2, VS_0.5, and Corpus GeoMean PPL (Mistral-7B-v0.3).
Success / Rule:   - Confirm synergistic interaction if (ON, ON) reduces 4-gram repeat by >= 50% relative vs (ON, OFF) (p < 0.05) AND reduces TruncRate by >= 70% relative vs (OFF, ON) (p < 0.05), while matching/exceeding Semi-AR B=32 on VS_0.5 and Corpus GeoMean PPL.
                  - Pivot / Method implication: If (ON, ON) already solves FM-4 cleanly at fixed hyperparameters, Phase B must either beat (ON, ON) significantly on Pareto/coverage (e.g., via phase-aware annealing) or focus on deeper principled control rather than claiming novelty for a trivial combination. If (ON, ON) still degrades Corpus GeoMean PPL (> 25) or CovQA Precision, that exact gap becomes the empirically justified design target for Phase B.
Guardrails:       CovQA NormRecall@8 & Precision@8 (on the 10 CovQA items in fm4_30) must not collapse; strict iso-NFE (no extra forward passes).
Data / split:     fm4_30 CovQA + InfChat (20q: 10 CovQA + 10 InfChat, K=8; optionally expand InfChat to 20q if variance is high).
Seeds:            Deterministic per-item seed=42 (post-Stage 0 patch).
Budget:           <= 0.9 GPU-h Modal A100-40GB (~$2.00; ~4–5 min per 20q run across 6–8 new cells split across 2 accounts).
Start rung:       Promoted immediately after Gate 1 (A5-0) is Green.
Exploratory-only: Sweeping alg_temp ∈ {0.5, 1.0, 1.5} or eos_suppress_frac ∈ {0.25, 0.35, 0.50} (deferred to Phase B if warranted).
```

---

### Card A5-4: Decoupled Canvas Length Trap `(L, T)` Control (Stage 2B)
```text
Question:         Holding the prompt set fixed and decoupling canvas length L from denoising step count T, does increasing initial [MASK] canvas length L genuinely increase premature truncation (ActLen < 16 / shrinking ActLen) rather than merely inflating raw trailing EOS token counts?
Hypothesis:       Even at fixed denoising budget T=64 (and fixed prompt set n=15), increasing canvas length L ∈ {32, 64, 128, 256} causes active pre-EOS length to collapse and TruncRate (ActLen < 16) + Spurious Refusal to rise sharply on confidence-greedy decoding (Dream maskgit+ & LLaDA entropy/maskgit+), confirming a true Canvas Length Trap independent of step-count scaling and denominator artifacts.
Baseline:         L = 32 and L = 64 at fixed T = 64 (and matched L = T = 64) on the exact same n=15 InfChat prompts.
Variant:          Two orthogonal sweeps on the EXACT SAME 15 InfChat prompts (K=8, BF16+FP32) for Dream-Inst (`maskgit_plus`) and LLaDA-Inst (`entropy`):
                  - Fixed-T sweep: T = 64 fixed, L ∈ {64, 128, 256} (isolates canvas length L; note r = L/T increases).
                  - Matched-rate sweep: L = T ∈ {32, 64, 128, 256} (isolates canvas length L at fixed r = 1 token/step).
Primary metric:   TruncRate (ActLen < 16) and Mean Active Pre-EOS Length (ActLen) — strictly replacing raw EarlyEOS% as the primary endpoint to avoid trailing-padding denominator bias.
Success / Rule:   Confirm Canvas Length Trap if BOTH sweeps show statistically significant monotonic increase in TruncRate (or decrease in ActLen / increase in absolute early-EOS arrival at pos < 32) from L=64 to L=256 (paired permutation p < 0.05). If TruncRate stays flat while only raw EarlyEOS% rises, retract the Canvas Length Trap claim as a metric denominator artifact.
Guardrails:       Identical prompt IDs (n=15) across every L; report Corpus GeoMean PPL, Distinct-2, and Spurious Refusal rate over all 15 prompts.
Data / split:     First 15 harmless prompts of INFINITY-CHAT100 pilot (K=8, verified non-sensitive).
Seeds:            Deterministic per-item seed=42.
Budget:           <= 0.8 GPU-h Modal A100-40GB (~$1.80, runnable in parallel with A5-3 across 2 accounts).
Start rung:       Promoted after Gate 1 (A5-0).
Exploratory-only: Spatial quartile Q1..Q4 EOS density heatmap vs absolute token index (0..31, 32..63, ...).
```

---

### Card A5-5 (DROPPED AT GATE 2A): FM-3 Re-Scoping — Archived Negative Control
> **Gate 2A Decision (2026-12-01): SKIPPED / DROPPED.** Native `BF16` `PopQA Full (200q, K=8)` in `results/phase_a_bf16/acc3_fm3_popqa_full/` conclusively refuted `FM-3` on both architectures (`Dream`: `dHead=-0.0088, p=0.643`, `dTail=-0.0037, p=0.874`, `R-THR=0.990 [0.837, 1.124]`; `LLaDA`: `dHead=-0.0200, p=0.345`, `dTail=+0.0037, p=0.746`, `R-THR=1.092 [0.930, 1.298]`). Per the pre-committed drop rule below, **we do not spend further GPU on `A5-5`**; instead, we report this clean negative control briefly in the paper and focus 100% of our diagnostic & Phase B effort on **Universal Greedy-Commitment Collapse (`FM-4` & Twin Homogenization)**.

```text
Status:           DROPPED (Negative Control Confirmed on PopQA Full 200q BF16)
Budget saved:     ~$1.40 Modal A100 + Stage 3 dev/eval time
Paper treatment:  Brief control subsection reporting that valid non-sequential entropy decoding preserves PopQA Head & Tail accuracy under 4x step compression (T=64->16) on both Dream-7B and LLaDA-8B, whereas legacy fp16 NaN-induced LTR parallel decoding fractured multi-subword entities (verified via A3 in Card A5-2).
```

---

## 3. Phase A.5 → Phase B Handoff Checklist (Gates 1–4)

Phase B (`PA-AMR` or revised training-free method) and Full `445q` runs remain **LOCKED** until ALL 4 gates below are checked:

- [x] **Gate 1 (`A5-0` Numerical Integrity):** 8/8 numerical checklist items pass (`40/40` `pytest` green across `FP16`/`BF16`/`FP32` including `entropy` & `alg_temp > 0`), `p_raw` LEM & entity-span extraction verified, `Corpus GeoMean PPL` fixed, resume seed invariance verified, T4 VRAM `6.59 GB <= 12.5 GB`, hardcoded paths removed, `requirements.txt` committed.
- [x] **Gate 2 (`A5-1` & `A5-2` Native `BF16` Readout):** All `35` `BF16` runs evaluated with `Corpus GeoMean PPL` & paired DiD permutation tests; `A1/A2/A3` disentanglement completed (`A3` matches legacy `A0`, `A1~A2`); Unified Scenario B locked.
- [x] **Gate 3 (`A5-3`, `A5-4`, `A5-5` Mechanistic Validity):** Symmetric 2×2 Factorial `(ON, ON)` completed on both `Dream-Inst` and `LLaDA-Inst` (`entropy` & `maskgit+`); Decoupled Canvas `(L, T)` completed on identical `n=15` prompt set; `FM-3` formally Dropped with `PopQA Full 200q BF16` evidence.
- [x] **Gate 4 / Gate 4B (`PROBLEM_SCOPE_V3.1.md` Freeze — SIGNED OFF `2026-12-02`):** Phase A.5+ (`WS-1` → `WS-4`, `29` additional Native `BF16+FP32` runs + `WS-1` `H1/H2` factorial & `WS-3` 3-branch EOS intervention) completed and evaluated; Gate 4B closed as **Scenario A/B (Strong Conditional GO)**. Frozen scope and Phase B criteria locked in [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md) and [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md).
