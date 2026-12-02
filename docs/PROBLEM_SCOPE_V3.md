# Diffusion Collapse — Frozen Problem Scope & Paper Blueprint (v3 — Post-Phase A.5 Revalidation)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Status:** **SUPERSEDED BY [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md) (Gate 4B Closed — Scenario A/B: Strong Conditional GO)** (Archived V3 blueprint; originally built on [PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md) and superseded after Phase A.5+ in [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md))
> **Frozen Protocol:** [configs/r6_protocol.yaml](../configs/r6_protocol.yaml) (`seed=42`, `445` frozen questions in `data/frozen/`, `Mistral-7B-v0.3` Corpus GeoMean PPL, `BAAI/bge-m3` `VS_0.5`)

---

## 1. Frozen Problem Statement & Causal Thesis

### 1.1. Core Research Problem
**Diagnosing and Mitigating Inference-Time Homogenization and Greedy-Commitment Collapse in Discrete Diffusion Large Language Models (dLLMs).**

### 1.2. The Closed Causal Arc (*The Diffusion Homogenization Paradox*)
Verified symmetrically across both **AR-initialized (`Dream-7B`)** and **From-scratch (`LLaDA-8B`)** dLLMs vs. their AR twins (`Qwen2.5-7B`, `Llama-3.1-8B`) in native `bfloat16`:

1. **Inference-Time Homogenization Paradox (Twin Control):**
   - Under all standard deterministic confidence/entropy samplers (`entropy`, `maskgit_plus`, `topk_margin`) — and even heuristic `Semi-AR Block (B=32)` — post-trained dLLMs **homogenize *worse* than their AR twins** (`VS_0.5 = 1.81–2.40`, `Clusters = 2.73–7.47`, `Corpus GeoMean PPL = 14.59–33.85` on Dream / `8.42–33.85` on LLaDA vs. `VS_0.5 = 2.81–3.46`, `Corpus GeoMean PPL = 6.50–9.14` on tuned AR) and trail AR on `CovQA NormRecall@8` (`0.146–0.167` vs. `0.196–0.338`).
   - **Yet post-training did NOT erase diversity from dLLM weights:** unlocking position-selection stochasticity (`alg_temp=1.0` or `origin`) immediately lifts **both** dLLMs **above** AR `T=1.0` in semantic diversity (`VS_0.5 = 3.77–4.51` vs `3.25–3.46`) and multi-answer coverage (`CovQA NormRecall@8 = 0.275–0.338`), proving the bottleneck is **purely an inference-time decoding collapse**.

2. **Three Coupled Failure Mechanisms (2×2 Factorial Anatomy):**
   - **Mechanism 1 — *Early EOS Backward Flood* (Post-Training × Non-Sequential Commitment):** Base dLLMs remain clean (`Trunc = 0.4%–3.3%`, `Substantive = 92.5%–95.4%`). After SFT, global non-sequential commitment allows high-confidence EOS tokens to unlock in the trailing `[MASK]` canvas (`t <= 0.2T`) and flood backward (`Trunc = 69.6%–95.4%`, `ActLen = 4.8–35.8`), collapsing semantic clusters and causing premature stubs and spurious refusals. Decoupled `(L, T)` canvas sweeps show consistent directionality (`Trunc` rising with larger canvas `L` even at fixed `T=64`), while `Explicit LTR` (`A3`) shields against EOS flood (`Trunc = 10.0%`) only by sacrificing non-sequential diffusion (`rho_LTR = 1.000`).
   - **Mechanism 2 — *Failure Transmutation into Secondary Repetition* (`Probe 1`):** Naively suppressing EOS (`eos_suppress_frac = 0.35`) cures truncation (`Trunc -> 0.000`) but transmutes collapse into a **Secondary 4-gram Repetition Trap** (`4-gram Repeat = 15.6%–23.0%` Dream, `10.4%–13.4%` LLaDA), inflating clusters via padded lists and collapsing `Corpus GeoMean PPL` artificially to `3.11–3.76`.
   - **Mechanism 3 — *Incomplete Synergistic Recovery in Naive `(ON, ON)`* (`A5-3`):** Combining fixed EOS suppression (`0.35`) with constant position noise (`alg_temp = 1.0`) cures truncation (`0.0%–1.3%`), achieves `93.8%–97.5%` substantive responses, and unlocks `VS_0.5 = 3.86–4.27` & `CovQA = 0.263–0.375` — **yet still forces full-canvas length saturation (`ActLen = 125.7–126.2`) and `4.7%–10.2%` residual 4-gram repetition** (`Corpus GeoMean PPL = 4.79–5.31`) on short-answer prompts.

3. **Explicit Negative Controls (Retracted / Scoped Out of Main Claims):**
   - **No Asymmetric PopQA Tail Collapse under valid `BF16` entropy (`FM-3` dropped):** At $T=64 \to 16$ (`200q`), both `Dream` (`R-THR = 0.990`, $p=0.874$) and `LLaDA` (`R-THR = 1.092`, $p=0.746$) preserve Head and Tail accuracy; legacy `NF4+fp16` Tail degradation was traced forensically to an upstream `float16` `log(p + 1e-10)` `NaN` artifact inducing parallel LTR unmasking (plus a `T=0.6` vs `T=1.0` LEM mismatch in legacy LLaDA logging).
   - **No Post-Training `CovQA` Resistance Claim & No `AR-init vs From-scratch` Dichotomy:** Paired DiD tests on `BF16` are non-significant ($p = 0.255–1.000$), and `Dream-7B` exhibits the exact same greedy-commitment collapse family as `LLaDA-8B`.

---

## 2. ACL 2027 Novelty Positioning (Beyond Prior Work)

- **vs. *LLaDA (Nie et al., 2025)*:** LLaDA noted `<|eot_id|>` flooding under `low_confidence` and used `Semi-AR B=32` as a heuristic workaround. We prove across **both** `Dream-7B` and `LLaDA-8B` that: (1) `Semi-AR B=32` still fails substantially on Dream (`Trunc = 58.8%`) and severely compresses diversity on LLaDA (`VS_0.5 = 2.328`, `D2 = 0.410`), (2) blocking EOS alone merely shifts collapse into **Secondary 4-gram Repetition**, and (3) standard deterministic dLLM decoding homogenizes outputs *worse* than AR twins despite higher latent weight diversity.
- **vs. *ReMDM (2025)* / *Fast-dLLM (ICLR 2026)*:** Evaluated under our **k-sample Distributional Homogenization & Multi-Answer Coverage Lens** (`VS_0.5`, `Corpus GeoMean PPL`, `CovQA NormRecall@8`) rather than single-sample `pass@1`, strictly at **iso-NFE**.

---

## 3. In-Scope vs. Out-of-Scope

- **In-Scope:** Native `bfloat16` weights + `float32` sampler arithmetic on `Dream-7B` & `LLaDA-8B` vs `Qwen2.5-7B` & `Llama-3.1-8B`; `445` frozen questions (`CoverageQA 145`, `PopQA-Stratified 200`, `INFINITY-CHAT100 100`); `2×2` causal decoding diagnostics; **Phase B training-free iso-NFE controller**; and **Phase C Dual-Annotator Human Audit (`n=120–150`, Krippendorff's $\alpha$)**.
- **Out-of-Scope:** Multi-generation recursive synthetic pretraining collapse, SFT/RLHF weight retraining, low-level CUDA kernel optimization, and `FM-3` long-tail step-compression claims.

---

## 4. Exact Phase B Design Requirements (Locked at Gate 4)

To earn acceptance over **`Semi-AR B=32`** AND **`Naive (ON, ON)`** under strict **iso-NFE** (`forward passes == T`) across both `Dream-7B-Instruct` and `LLaDA-8B-Instruct`, the Phase B controller must satisfy ALL 5 quantitative criteria simultaneously:

1. **Zero Premature Truncation (`TruncRate < 0.05`, `SpuriousRefusal <= 0.05`)** via prefix-aware / progressive EOS gating rather than blind fixed-fraction suppression.
2. **Natural Length Adaptation (Break `ActLen = 126` Saturation):** Allow short-answer prompts (`infchat_032`, `infchat_035`) to terminate cleanly once prefix content commits, eliminating padded list loops.
3. **Eliminate Secondary Repetition (`4-gram Repeat < 0.02`, `Distinct-2 >= 0.60`)** — strictly beating `(ON, ON)` (`0.047–0.102`).
4. **Preserve Latent Diversity & Coverage (`VS_0.5 >= 3.80`, `CovQA NormRecall@8 >= 0.27`)** — strictly beating `Semi-AR B=32` (`VS_0.5 ~ 2.32`, `CovQA ~ 0.21–0.26`) and matching/beating `AR T=1.0`.
5. **Restore Natural Fluency (`Corpus GeoMean PPL` in clean `8.0–14.0` range without loop-deflation)** via late-phase temperature annealing ($\tau_{\text{alg}}(t) \to 0$) + optional local anti-repetition penalty, beating `ReMDM-cap` at equal NFE.
