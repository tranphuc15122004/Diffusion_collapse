# Unified Deliberation Dossier (2026-12-29)

## Purpose
Reconcile, critique, and synthesize **three independent evaluations & plans** for the ACL 2027 Theme Track (*Homogenization and Knowledge Collapse in LLMs*) paper *"Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models"* (`overleaf_paper/`), so the team can **lock ONE unified, clean, realistic, ACL Main `4.0–4.5/5` research & execution package** covering:
1. **Refined Core Insight Story**
2. **Next-Generation Algorithm Spec (`v2`)** aligned with the insight and empirically justified
3. **Forensic Fixes + Minimal Sufficient Experiment & Model Matrix**
4. **Phased Execution Roadmap + Hard PASS/PIVOT/ABORT Gates**

---

## Inventory of Sources to Synthesize & Stress-Test

### Source 1 — Current Overleaf Manuscript (`overleaf_paper/`, pulled 2026-12-29, 25 pages: 8p Main + App. A–G)
- **Title:** *Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models*
- **Method:** `SCOUT` (v1) — 16 top first-token candidates → 2-pass greedy completions on 16 slots → 3-prompt Yes/No log-odds `s(v)` clipped `[-6.9, 6.9]` → sample opening `q(v) ∝ exp(z(v)/4 + 2.5 s(v))` → discard tentative completions → 23-step fresh left-to-right prefix-preferred decoding (max 46 tokens, 67/256 seq evals spent on lookahead).
- **What Dec 29 Overleaf ALREADY has:**
  - CoverageQA (`n=95`, 5 seeds, 8 baselines): LLaDA `63.50% / R@8 12.08% / #Ans 1.87` (Det `59.34/7.20/1.06`; EGI `53.92/11.72/1.80`), Dream `67.84% / 14.48% / 2.27` (Det `51.24/6.45/0.99`; EGI `46.89/11.86/1.84`). Matched vs Det `+0.59 / +0.79`; vs EGI `+0.02 [-0.11, 0.14]` / `+0.08 [-0.03, 0.19]` (Acc `+9.58 / +20.95`).
  - Within-question shift (*"One example is"*) + **201 matched QAMPARI pairs w/ proof passages** (`2<=b<=6` vs `b=1` partner): matched crossover `+0.34 [0.24, 0.44]` / `+0.53 [0.42, 0.64]`.
  - **Common-schedule replay** (seeds 1201, 1301): relative to early visible opening, `hidden` costs `0.11 / 0.14` matched (`-5.6 / -21.7` Acc), `drawn late` costs `0.19 / 0.18` matched even when visible.
  - **5 diffusion checkpoints** (`LLaDA`, `Dream`, `Base` x2, `LLaDA2.0-mini`) + AR controls (`Llama-3.1-8B`, `Qwen2.5-7B`).
  - **Infinity-Chat (50)** + **NoveltyBench (60)** + 4 LLM judges (3 judges +0.65/+0.22 vs EGI; 4th judge GPT Luna: DAEDAL 3.50/3.26 > SCOUT 3.28/3.10 n.s.).
  - **Failure of SCOUT v1 on QAMPARI shared openings (Table A3):** `20.30% / 0.59` (LLaDA), `35.45% / 0.91` (Dream) vs `Prefix T=0.6` `43.16% / 1.01` and `58.43% / 1.34` (-23 pp Acc!). Even on `b=1` partners, LLaDA SCOUT loses `-7.0` Acc vs Det (`22.20%` vs `29.23%`). Attempted branch-search (`0.95` threshold) hits exact `b` on only `13/201` and `17/201` (`+0.02 / +0.04`).
  - **List-only paradox (Table 3):** Returning 2-pass tentative completions directly achieves `64.08% / 1.85` (LLaDA) and `68.61% / 2.24` (Dream) — higher Acc, same coverage, `6.6–7.2×` faster.

### Source 2 — Dec 28 Unified Upgrade Plan (`docs/acl_45_upgrade_plan_2026-12-28/`)
- **Core thesis:** Reframe to *Mechanistic Analysis-First* with **2 MDLM-exclusive pillars** against `REFT` (`2605.28295`), `EGI` (`2609.34509`), `FFS` (`2610.24795`):
  1. *Latent Branch-Point Alignment (`b`, non-oracle `b̂`)*
  2. *Bidirectional Late-Context Backward Suppression (`(b, t*)`)* — tested across **3-tier architecture spectrum**: Full-Canvas MDLM (`LLaDA`, `Dream`) → Block-Diffusion (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`, intra-block vs cross-block boundary) → Causal AR (`Qwen2.5`, `Llama-3.1`, zero backward suppression by construction).
- **Forensic `#0` bugs STILL PRESENT in code/Overleaf as of Dec 29:**
  - `F0.1`: `106/3,150` alias mis-mapping (`40/95` test questions) in `src/metrics/knowledge.py`.
  - `F0.2`: `rank_chunk_size=1` forced in `b200_arms.py:121` and `llada_sampler.py:640` artificially slowing `Det` `~2×`.
  - `F0.8`: `momo4382/QAMPARI` link in `tables/data.tex:30`; 5 `To appear` entries in `refs.bib` (including `hashemzadeh2026order`, `lin2026repair` ICLR 2027).
- **Algorithm `v2` proposed on Dec 28 (`02_ALGORITHM_V2_SPEC.md`):** `UPGRADE-PROBE` — `①` non-oracle `b̂` (pilot token-trie or step-1 entropy) + `②` Branch-Before-Context schedule (0 extra NFE, block `j > b̂` and `<EOS>`), **turning OFF `exp(β s)` by default** (bounded Bayes gate as optional rung 3).
- **Datasets proposed on Dec 28:** Drop `Infinity-Chat` from Main (`IC-C` ≤2 sentences + App table); build 3 new datasets: `#3` Natural Shared-Prefix (`N>=80` no-passage), `#4` Clean Held-Out (`N=150–200`, 0% overlap), `#5b` Constrained Path/Graph Symbolic DAG (`4–8` steps, deterministic verifier). Schedule: skip Jan 4, 2027 ARR deadline (`~20–78h` 2× B200 + 7–24 engineer-days).

### Source 3 — Dec 29 Parallel Codex CLI Deep Audit & Method Proposal (`docs/acl2027_theme_review_2026-12-29/`)
- **Blind Review (`REVIEW_VI.md`, `3/5 Findings`):** Independent ARR Theme Track audit + 39-item `REVISION_TRACKER.xlsx`.
- **New Empirical Findings ALREADY COMPUTED from Real Saved Logs (`posthoc.csv`, 316 rows; `allocation_probe.csv`, 24 rows):**
  1. **Representation Capacity Loss `L(h)`:** Limiting each first token to `h=1` answer loses only `0.004 / 0.008` answers on CoverageQA and `0.040 / 0.097` on QAMPARI `b=1` partners, **but `0.266 [0.201, 0.336]` / `0.396 [0.316, 0.480]` on QAMPARI shared openings** (`b ∈ [2..6]`). Giving `h=2` slots to **just the top-2 roots** cuts real v1-table loss from `0.273 → 0.061` (LLaDA) and `0.381 → 0.091` (Dream) (**~76–79% recovery**, matching expanding all 8 roots `0.061 / 0.088`!).
  2. **Misrouting bug in SCOUT v1:** `v1` routes **`33.1%` (LLaDA) and `13.4%` (Dream)** of QAMPARI shared-opening batches to `"open"` (skipping verification!) because 2-pass completions fail to stop within 12 tokens.
  3. **Single-point `b̂` estimators fail on QAMPARI:** `v1` move hits exact `b` on only `5.2% / 8.7%`; `EGI` hits `18.2% / 22.6%`; **even cross-seed `Prefix` pilot-trie divergence hits exact `b` on only `24.1% / 27.1%`!** (Directly challenges Dec 28 `UPGRADE-PROBE`'s pilot-trie `≥60%` exact `b` assumption!)
  4. **Superadditive Selection × Visibility Interaction (`T.matched4.interaction`):** Using common minimum `m` across all 4 replay cells on CoverageQA:
     - `U(m)` interaction `I = +0.095 [0.034, 0.163]` (LLaDA) and `+0.093 [0.034, 0.157]` (Dream) (`+0.176/+0.107` visible vs `+0.081/+0.015` hidden).
     - Raw `#Ans` interaction `+0.253 / +0.311`; Acc interaction `+0.46 [-5.07, 6.25]` / `+6.78 [2.30, 11.18]` pp.
  5. **Direct Collision Probability `C = 2 - U(2)` on Common Eligible Intersection (`n>=2`):**
     - `SCOUT vs Det` (60/59 Qs): **`-31.92 [-39.65, -24.10]` pp** / **`-33.50 [-40.10, -27.08]` pp**.
     - `SCOUT vs EGI`: `-0.90 [-8.09, 6.51]` / `-2.32 [-7.77, 3.54]` (unresolved; EGI gap is accuracy).
     - `SCOUT vs β=0` (59/59 Qs): **`+23.31 [17.82, 29.24]` pp** / **`+15.57 [9.07, 22.09]` pp** — **verification restores +14.8/+18.3 pp Acc at the direct measurable cost of +23.3/+15.6 pp higher collision among correct answers!**
  6. **Removing all 48 Country Questions (47 non-country CoverageQA Qs):**
     - `SCOUT vs Det`: matched `ΔU = +0.174 [0.062, 0.309]` / `+0.262 [0.117, 0.439]`; common-intersection `ΔC = -30.03 / -34.98` pp!
     - `SCOUT vs EGI`: Acc `+17.61 / +26.86` pp; matched `ΔU = -0.120 [-0.259, -0.00005]` / `+0.021 [-0.067, 0.105]`.
  7. **Opportunity-controlled QAMPARI check (`94/96` Qs where both `b` and `1` had ≥2 non-stop options in all 8 draws):** `b` still beats token 1 by `+0.292 [0.190, 0.399]` / `+0.385 [0.272, 0.502]`.
  8. **CPU Reallocation Probe (`allocation_probe.csv`):** Reallocating probability on v1's 1-per-root list (subject to non-decreasing expected check score) gains only `+0.043 / +0.149` answers while losing `-1.07 / -0.39` Acc.
- **Algorithm `v2` proposed on Dec 29 (`METHOD_VI.md` + `branch_core.py`):** **Two-Continuation Branching (`Deep-2`)** — keep v1 fast path for 1-token answers; otherwise expand top-2 roots sequentially tokens `2..6`, fork at `j = argmax(reach^2 * 2ac)`, keep 2 continuations per top-2 root (max 10 leaves), score with v1 judge (`exp(2.5 s)`), commit prefix up to `j` (`≤61` seq evals ≤ 67 of v1). Crisp ablation ladder: `A (v1 8-root 2-pass)` → `B (deep 1-branch)` → `C (deep 2-branch, commit pos-1)` → `D (deep 2-branch, commit to j)` → `E (change j selection rule)`.

---

## Core Tensions Requiring Resolution by Neon & Astra 6.3

1. **Insight Architecture Tension:**
   - How do we integrate **(i) Dec 28's 2-pillar MDLM-exclusive story** (*Branch-Point Alignment* + *Bidirectional Late-Context Backward Suppression* across Full-Canvas / Block-Diffusion / AR, sharp separation from `REFT`/`EGI`/`FFS`) with **(ii) Dec 29's empirical discoveries** (*Superadditive Selection × Visibility interaction `I = +0.095/+0.093`*, *Direct Collision `C` & the Verification Accuracy–Homogenization Trade-off `+23.3/+15.6` pp*, and *Single-Root Representation Bottleneck `L(h)`*) into ONE coherent, non-bloated ACL Theme Track story?
2. **Algorithm `v2` Design Tension (CRITICAL!):**
   - Compare THREE concrete candidates + hybrids:
     - **Candidate 1 (`Dec 29 Deep-2`, `branch_core.py`):** Sequential 2..6 completion on top-2 roots + `argmax(reach^2 * 2ac)` 2-way fork + commit prefix to `j` + v1 judge (`exp(2.5 s)`). *Risks:* still uses unbounded `exp(2.5 s)` (which inflates collision `+23.3/+15.6` pp & may still hurt LLaDA QAMPARI `b=1` partners `-7.0` Acc!), still has wall-clock latency cost of 3-prompt judging (`~4s` vs `2.3s` EGI), and still triggers the `list-only ≈ full` question on short answers!
     - **Candidate 2 (`Dec 28 UPGRADE-PROBE`):** Pilot-trie or early-entropy `b̂` + Branch-Before-Context (`0` extra NFE, no `exp(β s)`). *Risks:* Dec 29 `posthoc.csv` already showed pilot-trie hits exact `b` only `24.1% / 27.1%` on QAMPARI, AND `Prefix T=0.6` alone only gets `1.44 / 1.61` on CoverageQA (trailing EGI `1.80 / 1.84`)!
     - **Candidate 3 (`Online Prefix-Conditioned Branch Exploration` ± Optional Bounded Gate):** Step left-to-right (blocking `j > i` and `<EOS>` → zero backward suppression!), detect the first uncertain token `i` online (`H_i >= τ_H` or `p_max <= τ_p`) at 0 extra NFE, broaden sampling once at `b̂ = i` (controlled temperature/nucleus), then revert to confidence order — optionally paired with either `Deep-2` leaf scoring OR a bounded calibrated gate `ε + (1-ε)σ((s-τ)/T_cal)`.
   - Which **exact algorithm design + minimal Rung-1 Dev Shoot-out** should we lock so that GPU time settles this cleanly and decisively?
3. **Forensic `#0` + Evaluation Hygiene:**
   - What is the exact non-negotiable `#0` checklist (e.g., `F0.1` `106/3,150` alias bug, `F0.2` `rank_chunk_size=1`, `F0.8` `ICLR 2027 To appear` + `momo4382`, `R03` Table 3 seed mismatch, `S5` fresh held-out confirmation split so we NEVER confirm `v2` on the already-inspected 201 QAMPARI pairs / 95 CoverageQA)?
4. **Scope, Datasets & Models (Budget vs. 4.5/5 Impact):**
   - Look at the server reality (`docs/B200_SERVER_PATHS.md` + `RUNBOOK`): we have `2× B200` offline with `LLaDA-8B-{Base,Inst}`, `Dream-7B-{Base,Inst}`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32` (already packaged via `run_block_scout_b200.sh`), `Llama-3.1-8B-{Base,Inst}`, `Qwen2.5-7B-{Base,Inst}`, plus local `RTX 3090`.
   - Should we keep `Infinity-Chat` as Boundary Condition (`IC-C`) and add `#5b Constrained Path/Graph DAG`, OR focus GPU strictly on CoverageQA + fresh QAMPARI held-out + 3-tier Backward Suppression + Block-Diffusion (`LLaDA2.0-mini` / `SDAR`)? Avoid scope bloat while locking Clear `4.0+` → `4.5/5`!
5. **Critique of Prior Docs:**
   - Identify specific flaws/blind spots in BOTH `docs/acl_45_upgrade_plan_2026-12-28/` and `docs/acl2027_theme_review_2026-12-29/` (`METHOD_VI.md`, `branch_core.py`, `REVIEW_VI.md`).
