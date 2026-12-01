# Diffusion Collapse — Frozen Problem Scope & Paper-Ready Diagnostic Blueprint (v2)

> [!WARNING]
> **STATUS REOPENED (2026-12-01 — Pending Phase A.5 Revalidation):** A numerical & statistical audit confirmed that upstream `Dream-7B` `entropy` produces `NaN` under `float16` (`1e-10 -> 0`), invalidating the NF4+fp16 AR-lock ($\rho_{\text{LTR}}=1.000$) and Dream PopQA `entropy` FM-3 claims (verified on native `bfloat16` trajectories in `results/phase_a_bf16/`). **Phase B (`PA-AMR`) and Full `445q` runs are PAUSED.** Follow [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md), [PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md), and [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md) until Gate 4 freezes `PROBLEM_SCOPE_V3.md`.

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Status:** ~~Problem Scope v2 (Post-R5 Refinement)~~ → **Reopened / Superseded by [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md)**
> **Companion Documents:** [r6_protocol.yaml](file:///home/tuantb/diffusion_collapse/configs/r6_protocol.yaml) (frozen config) | [PHASE_A_EXPERIMENT_CARDS.md](file:///home/tuantb/diffusion_collapse/docs/PHASE_A_EXPERIMENT_CARDS.md) (R0–R7 cards & decision rules) | [PHASE_A_IMPLEMENTATION_PLAN.md](file:///home/tuantb/diffusion_collapse/docs/PHASE_A_IMPLEMENTATION_PLAN.md) (Wave A0–A2 TDD plan & runbooks)
> **Frozen Seed:** `42` | **Primary Dev/Run GPU:** `1× NVIDIA Tesla T4 (16 GB, 4-bit NF4 + fp16 + sdpa)` | **Secondary/Audit GPU:** `RTX 3090 (24 GB, native bfloat16)`

---

## 1. Problem Statement, Causal Narrative & Scope

### 1.1 Core Research Problem

**Diagnosing and Mitigating Inference-Time Homogenization and Asymmetric Long-Tail Knowledge Collapse in Discrete Diffusion Large Language Models (dLLMs).**

Rather than four disconnected exploratory failure modes, the paper establishes a **single closed causal arc**:

1. **Counter-Intuitive Baseline Control (Twin-Model Alignment Comparison — Reframed FM-1 & FM-2):**

   - Under default step-matched decoding (`entropy`, 1 token/step), an AR-initialized dLLM (`Dream-7B`) is empirically **more resistant** to post-training (`Base -> Instruct`) multi-answer coverage collapse and semantic homogenization than its autoregressive twin (`Qwen2.5-7B`):
     - `CoverageQA Recall@8`: Dream `-0.0091` ($p=0.4905$) vs Qwen `-0.0352` ($p<10^{-4}$).
     - `INFINITY-CHAT100 VS_0.5`: Dream-Inst `3.501` vs Qwen-Inst `2.907` ($\Delta = +0.5943, p<10^{-4}$).
     - `PopQA R-THR_align`: Dream `0.963` vs Qwen `0.861`.
   - **The Hidden Cost:** This resistance comes at **`5.5×–6.2×` slower wall-clock latency** (`12,695s` vs `2,326s` Base; `12,110s` vs `1,953s` Instruct on R5) and **complete collapse of non-sequential unmasking** into strict autoregressive left-to-right order ($\rho_{\text{LTR}} = 1.000, H_{\text{ord}} = 0.000$).
   - **Controlled Verification Required in Phase A:** Verify whether this advantage holds after (i) removing prompt asymmetry on `INFINITY-CHAT100` (`unified_fewshot` for Instruct), (ii) comparing against an **AR temperature sweep** ($T_{\text{samp}} \in \{0.6, 0.8, 1.0\}$), and (iii) generalizing to a **from-scratch dLLM twin pair** (`LLaDA-8B` vs `Llama-3.1-8B`).
2. **The Inference-Time Collapse Bottleneck (Core Diagnostic Axes — FM-4 & FM-3):**
   The moment inference attempts to unlock either native promise of diffusion — **non-sequential remasking** or **parallel step compression ($T$)** — dLLMs fall into two distinct, quantifiable collapse mechanisms:

   - **Axis 1 — Static Remasking Collapse & Pareto Frontier (`FM-4`):**
     - Confidence-greedy global strategies (`maskgit_plus`, `topk_margin`) trigger an **Early EOS Backward Flood**, collapsing active length (`79.1 -> 12.2–13.2` tokens), wiping out `5.8×–7.8×` distinct semantic idea clusters (`19.60 -> 2.50 / 3.40`), halving Vendi diversity (`VS_0.5: 4.24 -> 2.20 / 2.88`), and causing extreme premature truncation/fluency collapse.
     - Meanwhile, `origin` (random unmasking), `entropy` (LTR-locked), and `Semi-AR Block (B=32)` span a **sharp Pareto frontier** between *distributional diversity / multi-answer recall* and *text fluency / coherence*.
   - **Axis 2 — Asymmetric Long-Tail Collapse under Parallel Step Compression (`FM-3`):**
     - Compressing denoising steps ($T = 64 \rightarrow 32 \rightarrow 16$) degrades rare factual entities **>5× faster** than popular entities (R5 pilot indication: `Tail Acc -57.7%` rel. vs `Head Acc -11.3%` rel., underpowered at $n=20, p=0.127$ -> scaled to $n=100+100$ in Phase A).
     - **White-Box Mechanism:** Parallel unmasking fractures multi-token rare entities (subword corruption) and triggers **Bidirectional Hallucination Self-Reinforcement**, where Leave-Entity-Masked confidence drift flips positive ($\Delta C_{\text{wrong}} = +0.0159$ at $T=16$ vs $-0.0257$ at $T=64$): bidirectional context actively confirms hallucinated tokens once committed.
3. **Phase B Target (Deferred until Phase A Diagnostic Suite is Paper-Ready):**

   - Design a **training-free** decoding controller — **PA-AMR (Phase-Aware Annealing-Margin Remasking)** — grounded in Phase A's verified `Dream-7B` + `LLaDA-8B` trajectory anatomy, evaluated under strict **iso-NFE** (equal forward-pass budget) against both static strategies, `Semi-AR (B=32)`, and 2025–2026 training-free baselines (`ReMDM` / confidence-threshold parallel decoding).

### 1.2 Novelty Positioning vs. 2025–2026 Literature

- **Explicitly acknowledged prior work (do NOT over-claim):**
  - *LLaDA (Nie et al., 2025)* already observed excessive `<|eot_id|>` generation under global `low_confidence` remasking on `LLaDA-Instruct` and proposed `Semi-AR Block (B=32)` as a heuristic fix.
  - *ReMDM (2025)*, *Fast-dLLM (ICLR 2026)*, *RemeDi (ICLR 2026)*, and *Lost in Diffusion (ACL 2026)* study parallel decoding accuracy drops, iterative remasking, and dLLM hallucination/premature termination.
- **Our distinct ACL 2027 Special Theme contributions:**
  1. **Distributional Knowledge & Homogenization Lens:** First controlled twin-architecture study (`Dream/Qwen` + `LLaDA/Llama-3.1`) measuring *multi-answer recall coverage*, *Head-vs-Tail retention asymmetry*, and *k-sample semantic homogenization* (`VS_0.5`, idea clusters) rather than single-sample `pass@1`.
  2. **Causal White-Box Trajectory Diagnostics:** Connecting *Early EOS Backward Flood* directly to semantic cluster collapse & the remasking Pareto frontier (including `Semi-AR B=32`), and exposing *Bidirectional Hallucination Self-Reinforcement* ($\Delta C_{\text{wrong}} > 0$) behind asymmetric long-tail erasure under parallel step compression.
  3. **Iso-NFE Training-Free Mitigation (Phase B):** Breaking the diversity–fluency–tail-retention Pareto frontier without retraining weights or inflating NFE.

### 1.3 In-Scope vs. Out-of-Scope

- **In-Scope:** White-box trajectory diagnostics on 7B–8B dLLMs (`Dream-7B`, `LLaDA-8B`) vs AR twins (`Qwen2.5-7B`, `Llama-3.1-8B`), decoding/remasking dynamics, `4-bit NF4` execution on T4 paired with `bfloat16` quantization-sensitivity audit / full runs on RTX 3090.
- **Out-of-Scope:** Multi-generation recursive synthetic pretraining ("model collapse" across training generations), SFT/RLHF weight retraining, low-level CUDA kernel optimization.

---

## 2. Frozen Datasets & Sampling Design (`seed=42`, Total = `445` Questions)

All files are frozen in `data/frozen/` with `0` cross-dataset overlap ([manifest.json](file:///home/tuantb/diffusion_collapse/data/frozen/manifest.json)).

| Dataset                                               |                    Full Size                    | Pilot Gate Size | Sampling Budget (v2)                                                                                                         | Prompt Protocol                                                                                                                            | Primary Diagnostic Target                                                                                                                                                 |
| :---------------------------------------------------- | :---------------------------------------------: | :-------------: | :--------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **CoverageQA** *(Wikidata, 6 domains)*        | **145** *(also report `in_105_core`)* |       30       | `max_new_tokens=64`, **`K=8`**                                                                                     | `unified_fewshot` (all models)                                                                                                           | Multi-answer knowledge coverage (`Norm Recall@8`, `Recall@8`, `Precision@8`), mode freezing                                                                         |
| **PopQA-Stratified** *(p80 Head vs p20 Tail)* |     **200** *(100 Head + 100 Tail)*     | 40 *(20+20)* | `max_new_tokens=64`, **`K=8`** *(revised from K=16 to double sweep capacity while keeping n=100 question power)* | `unified_fewshot` (all models)                                                                                                           | Asymmetric Head vs Tail collapse (`R-THR_align`, `R-THR_step`), LEM hallucination drift ($\Delta C_{\text{wrong}}$) under $T \in \{64, 32, 16\}$                  |
| **INFINITY-CHAT100** *(WildChat open-ended)*  |                  **100**                  |       30       | `max_new_tokens=128`, **`K=8`**                                                                                    | **Base → Inst control:** `unified_fewshot` for BOTH Base & Instruct. **Deployment / FM-4:** `chat_template` for Instruct. | Semantic homogenization (`VS_0.5`, `Clusters`), neutral fluency (`GeoMean PPL`, `ActLen`, `TruncRate`), unmasking order ($H_{\text{ord}}, \rho_{\text{LTR}}$) |

*Note on `CoverageQA` `|G|` distribution:* Across `n=145`, `|G|` ranges from `1` to `116` (median `22`, mean `21.38`, `30` questions have `|G| < 8`). Reporting both Full `145` and `in_105_core` guards against single-answer edge cases acting as `pass@8`.

---

## 3. Evaluation Metrics (Cleaned 2-Tier Hierarchy)

Secondary metrics (`MTLD`, `EBLR`, `VS_1`, `VS_inf`, `Total Claims`, `Idea Novelty Ratio`, `8×8 Cross-Model Similarity`) are logged automatically and moved to **Appendix / Supplementary Figures**.

### Tier 1 — Primary Output Metrics (Main Tables)

1. **Knowledge Coverage & Long-Tail Retention:**
   - `CovQA Recall@8` and **`Normalized Recall@8`** $= \frac{|\text{matched groups}|}{\min(K, |G|)} \in [0, 1]$ (oracle-capped recall), alongside `CovQA Precision@8`.
   - `PopQA Head Acc`, `PopQA Tail Acc`, paired linear drops ($\Delta\text{Head}, \Delta\text{Tail}$), and Retention Ratios:
     - $\text{R-THR}_{\text{align}} = \frac{\text{Acc}_{\text{Tail}}(\text{Inst})/\text{Acc}_{\text{Tail}}(\text{Base})}{\text{Acc}_{\text{Head}}(\text{Inst})/\text{Acc}_{\text{Head}}(\text{Base})}$
     - $\text{R-THR}_{\text{step}}(T) = \frac{\text{Acc}_{\text{Tail}}(T)/\text{Acc}_{\text{Tail}}(64)}{\text{Acc}_{\text{Head}}(T)/\text{Acc}_{\text{Head}}(64)}$
2. **Semantic Diversity & Unbiased Fluency:**
   - `Vendi Score (VS_0.5)` using `BAAI/bge-m3` L2-normalized embeddings, and `Distinct Idea Clusters` (cosine threshold `0.78`).
   - **Unbiased `External PPL`:** Scored by **`mistralai/Mistral-7B-v0.3`** (Base model, ungated, completely outside both Qwen/Dream and Llama/LLaDA families/tokenizers). Report **Geometric-Mean PPL** ($\exp(\overline{\text{NLL}})$) + **Median PPL** (eliminating single-outlier arithmetic blow-up seen in R5).
   - **Fluency Guardrails:** Mean `ActLen` (pre-EOS active tokens), **`Degenerate Truncation Rate`** (`ActLen < 16` tokens on `INFINITY-CHAT100`), and **`Distinct-2`** (guards against degenerate repetition achieving artificially low PPL).

### Tier 2 — White-Box Trajectory Diagnostics (Causal Mechanism)

1. **Generation Order Collapse (`FM-2`):** `Unmasking Order Entropy` ($H_{\text{ord}}$, bits) and `Spearman LTR Correlation` ($\rho_{\text{LTR}}$) computed strictly on `active_pre_eos` tokens (with model-specific `stop_token_ids`).
2. **Bidirectional Hallucination Self-Reinforcement (`FM-3`):** **Leave-Entity-Masked Confidence Drift** ($\Delta C_{\text{wrong}}, \Delta C_{\text{right}} = P_{\text{LEM}}^{(T)} - P^{(t_{\text{unmask}})}$), with `shift_logits=True` for `Dream-7B` and `shift_logits=False` for `LLaDA-8B`.
3. **Early EOS Backward Flood (`FM-4`):**
   - **`Early EOS-Flood Rate`:** (a) fraction of tokens unmasked during the first `20%` of steps ($t \le \lfloor 0.2T \rfloor$) that are stop/EOS tokens, and (b) % of samples whose *first* EOS position enters the prefix (`pos < L/2`) during early steps.
   - **`Stepwise Mask Entropy Trajectory` ($H_t$):** Shannon entropy (bits) over remaining `[MASK]` positions vs normalized step $t/T$.

### Statistical Rigor Standard (Paper-Ready)

- **95% CIs:** Question-level bootstrap (`10,000` resamples, `seed=42`).
- **Hypothesis Tests:** Exact/Monte-Carlo paired permutation tests (`10,000` permutations) by question ID.
- **Multiplicity Control:** **Holm-Bonferroni** family-wise error adjustment across each comparison table.
- **Qualitative Validation (Phase A3):** Human/dual-annotator spot-check (`n = 120–150` stratified responses, reporting Krippendorff's $\alpha$) verifying coherence vs `Mistral-7B-v0.3` PPL and classifying `FM-3` tail failures (subword fracture vs plausible entity swap vs refusal).

---

## 4. Control & Baseline Architecture (3 Layers)

### Layer 1 — Twin-Architecture Controls (Phase A)

- **Pair 1 (AR-initialized dLLM vs AR):**
  - `Dream-org/Dream-v0-Base-7B` & `Dream-org/Dream-v0-Instruct-7B`
  - `Qwen/Qwen2.5-7B` & `Qwen/Qwen2.5-7B-Instruct` (**+ AR Temp Sweep `T_samp ∈ {0.6, 0.8, 1.0}`**)
- **Pair 2 (From-scratch dLLM vs AR):**
  - `GSAI-ML/LLaDA-8B-Base` & `GSAI-ML/LLaDA-8B-Instruct` (`mask_id=126336`, `eos_id=126081`, `shift_logits=False`)
  - `meta-llama/Meta-Llama-3.1-8B` & `meta-llama/Meta-Llama-3.1-8B-Instruct` (**+ AR Temp Sweep `T_samp ∈ {0.6, 0.8, 1.0}`**)

### Layer 2 — Standard dLLM Decoding & Compression Baselines (Phase A)

- **5 Decoding Regimes (FM-4 Pareto Plane):**
  1. `origin` (random unmasking)
  2. `entropy` (min-entropy unmasking)
  3. `maskgit_plus` / `low_confidence` (max top-1 prob)
  4. `topk_margin` (max top-1 minus top-2 margin)
  5. **`semi_ar_b32`** (Semi-Autoregressive block decoding, `block_length=32` — official LLaDA-Instruct standard, applied to **both** `LLaDA-8B` and `Dream-7B`)
- **Parallel Step Compression Grid (FM-3):** $T \in \{64, 32, 16\}$ on `PopQA-Stratified` (`200q`, `K=8`) with `LEM` enabled.

### Layer 3 — Training-Free SOTA & PA-AMR Ablations (Deferred to Phase B)

- `maskgit_plus + EOS Early Suppression` (minimal EOS-only control)
- `entropy (alg_temp > 0)` (fixed Gumbel temperature noise vs phase annealing)
- **External 2025–2026 Training-Free Baseline:** `ReMDM-cap` and/or `Confidence-Threshold Parallel` (Fast-dLLM style) under strict **iso-NFE** accounting
- **PA-AMR (Full)** + systematic ablations (*w/o EOS suppression*, *w/o phase annealing*, *w/o confidence-drop remasking at equal NFE*)

---

## 5. Phase A Execution Plan (Paper-Ready Diagnostic Suite — Before Phase B)

Following the **R0–R7 Feedback Ladder**, every expensive run is gated by a cheap diagnostic check. All scripts support **per-question JSONL resumption** and **`--precision {nf4,bf16}`** for seamless portability between **T4 (`nf4`, full control)** and **RTX 3090 (`bf16`, opportunistic)**.

### Phase A Experiment Cards & Staged Waves

| Wave                                                              | Scope & Runs                                                                                                                                                                                                                                                             | Locked Primary Check / Gate                                                                                                                                                                     |                   Est. Time on T4 (`nf4`)                   | Est. Time on RTX 3090 (`bf16`) |
| :---------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-----------------------------------------------------------: | :------------------------------: |
| **A0: Plumbing & Neutral Eval Upgrade**                     | Implement `llada_sampler.py`, `semi_ar_b32`, `--precision nf4\|bf16`, `Mistral-7B-v0.3` PPL, dynamic `stop_ids`/`shift_logits`, `Norm Recall@8`, `TruncRate`, `Early EOS Rate`. Run unit tests + `smoke10` on `LLaDA-8B` & `Llama-3.1-8B`.        | **R1–R4 Green:** 0 test failures, `smoke10` VRAM `<= 12.5 GB` (T4) / `<= 22.5 GB` (3090), finite trajectories & LEM.                                                               |                        `~0.5 GPU-h`                        |          `~0.2 GPU-h`          |
| **A1.1: Dream/Qwen Confounder Fixes**                       | (1) Re-score all R5 runs with `Mistral-7B-v0.3` PPL; (2) `Dream-Inst` & `Qwen-Inst` `unified_fewshot` on `InfChat` pilot (`30q`); (3) `Qwen-Inst` AR Temp Sweep `{0.6, 0.8, 1.0}` on pilot (`100q`); (4) `Dream-Inst` `semi_ar_b32` on `fm4_30`. | **Confounder Gate:** Does Dream's `VS_0.5` / `Recall@8` advantage survive `unified_fewshot` & `AR temp sweep`? Does `semi_ar_b32` still trail `origin`/`entropy` on Pareto? |                        `~3.2 GPU-h`                        |          `~1.0 GPU-h`          |
| **A1.2: `LLaDA-8B` vs `Llama-3.1-8B` Contingency Gate** | Mirror R5 on Pair 2 (`pilot 100q` Base/Inst + `Llama-Inst` temp sweep + `LLaDA-Inst` PopQA `T=32, 16` + `LLaDA-Inst` `fm4_30` across 5 decoding regimes).                                                                                                    | **Generalization Gate:** Quantify where `LLaDA-8B` (from-scratch) matches vs diverges from `Dream-7B` (AR-init) on FM-1/2, FM-3, FM-4. Lock exact Paper Thesis before scaling.        |                       `~14–16 GPU-h`                       |       `~4.5–5.5 GPU-h`       |
| **A2.1: FM-3 Full (`PopQA 200q`, `K=8`)**               | `T ∈ {64, 32, 16}` + LEM on `Dream-7B-Inst` and `LLaDA-8B-Inst` (200q: 100 Head + 100 Tail).                                                                                                                                                                      | **FM-3 Confirmation:** `Tail` relative drop significantly exceeds `Head` (`p < 0.01`, Holm-Bonferroni) & $\Delta C_{\text{wrong}}(T=16) > \Delta C_{\text{wrong}}(T=64)$.         | `~7.6 GPU-h` *(both dLLMs, T=32+16; T=64 shared w/ A2.2)* |          `~2.5 GPU-h`          |
| **A2.2: Twin Full Control (`445q`, `K=8`)**             | Full `445q` Base & Instruct (`unified_fewshot` + `chat_template` on `InfChat 100`) for `Dream/Qwen` + `LLaDA/Llama-3.1`, plus full AR Temp Sweep `{0.6, 0.8, 1.0}` for `Qwen-Inst` & `Llama-Inst`.                                                     | **Table 1 Paper-Ready:** Complete twin-pair statistics across all `445` questions with narrow 95% CIs.                                                                                  |  `~68 GPU-h` *(can batch overnight or offload to 3090)*  |          `~20 GPU-h`          |
| **A3: Qualitative Audit & Phase A Paper Freeze**            | 120–150 output error taxonomy + coherence spot-check ($\alpha$), Holm-Bonferroni stats, publication figures, and **Phase A Paper-Ready Diagnostic Report**.                                                                                                     | **Phase A -> Phase B Handoff:** Diagnostic Sections 1–4 locked; exact empirical failure targets defined for `PA-AMR` (Phase B).                                                        |                         Analysis only                         |          Analysis only          |

---

## 6. Hard Stop / Pivot Rules for Phase A

1. **If `AR Temp Sweep (0.8 / 1.0)` strictly dominates `Dream-Inst` and `LLaDA-Inst` on `VS_0.5` AND `CovQA Norm Recall@8` at equal `Mistral PPL`:** Reframe Section 3 cleanly — dLLMs do *not* hold an absolute diversity lead over tuned AR; instead, default `entropy` locks dLLMs into a worse latency–diversity point, making non-LTR remasking (`FM-4` / `PA-AMR`) *even more essential* to justify diffusion inference.
2. **If `LLaDA-8B` (from-scratch) shows *stronger* Base→Inst collapse than `Dream-7B` (AR-init) or different `FM-3`/`FM-4` behavior:** Keep **both** pairs as a headline comparative finding (*"AR-initialized vs. From-Scratch dLLMs exhibit distinct post-training vs. inference-time collapse signatures"*).
3. **If `PopQA Full (n=100+100)` fails to show `Tail` degrading faster than `Head` (`p >= 0.05`) on both dLLMs:** Drop the "Asymmetric Tail Collapse" claim for `FM-3` and pivot `FM-3` strictly to *overall factual degradation & bidirectional hallucination self-reinforcement* ($\Delta C_{\text{wrong}}$).
4. **Do NOT begin Phase B (`PA-AMR` tuning) until Waves A0 + A1.1 + A1.2 are complete and reviewed**, ensuring the algorithm directly solves verified, cross-architecture mechanisms rather than T4/Dream-specific artifacts.
