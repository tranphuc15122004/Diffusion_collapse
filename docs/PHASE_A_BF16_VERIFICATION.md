# Phase A Native BF16 Verification Report (3-Account Modal Run)

**Date:** 2026-12-01  
**Hardware:** `NVIDIA A100-SXM4-40GB` (Modal)  
**Precision:** Native `bfloat16` (`bf16`) across all 35 primary runs (+5 derived subsets = 40 evaluated runs)  
**PPL Evaluator:** `mistralai/Mistral-7B-v0.3` (`bf16`)  
**Total Cost:** `$0.00` billed across all 3 accounts (`tdphuc-work`: `$4.85/$30`, `no1ceboy`: `$8.27/$30`, `phuclk30`: `$4.88/$30`).

---

## 1. Execution & Artifact Summary

- **Account 1 (`tdphuc-work`, `acc1_dream_qwen`):** 14/14 runs (`rc=0`), including `probe3_dream_entropy_algtemp10` (which previously crashed in NF4/FP16 and completed cleanly here in native `bf16` with `20/20`, `peak_vram=19.841 GB`, `wall=254.43s`).
- **Account 2 (`no1ceboy`, `acc2_llada_llama` + unified GPU eval):** 14/14 runs (`rc=0`) + unified GPU evaluation (`evaluate_run.py` + `analyze_phase_a.py`) over all 40 directories.
- **Account 3 (`phuclk30`, `acc3_fm3_popqa_full`):** 7/7 runs (`rc=0`), PopQA Full (`n=200`) for Dream & LLaDA across `T ∈ {64, 32, 16}` + `probe4_llada_semi_ar_popqa_s16` (`n=40`).
- **Unified artifacts:**
  - Eval JSON: [phase_a_bf16_eval.json](../results/phase_a_bf16/all_runs/phase_a_bf16_eval.json)
  - Decision Memo: [PHASE_A_R5_DECISION_MEMO.md](../results/phase_a_bf16/all_runs/PHASE_A_R5_DECISION_MEMO.md)
  - Hypothesis Stats: [phase_a_stats.json](../results/phase_a_bf16/all_runs/phase_a_stats.json)
  - CPU Deep Diagnostics: [deep_cpu_diagnostics_bf16.json](../results/phase_a_bf16/all_runs/deep_cpu_diagnostics_bf16.json)

---

## 2. Verdict: What Held vs. What Was an NF4 Quantization Artifact

Running Phase A in native `bf16` fundamentally sharpens the paper problem & scope:

### A. INVALIDATED (NF4 Quantization Artifact — Drop from Core Claims)
**FM-3 (PopQA Tail Knowledge Collapse under `T=64 -> T=16`) does NOT hold in native `bf16`:**
- **Dream-7B-Inst (`PopQA Full, n=200`):**
  - NF4 (prior): `Head: 0.436 -> 0.384` (`p=0.0040`), `Tail: 0.126 -> 0.069` (`p_holm=0.0040`), `R-THR = 0.619 [0.372, 0.875]`, `3plus_tok` `-62.1%` (`p_holm=0.0036`).
  - **BF16 (verified):** `Head: 0.502 -> 0.494` (`Delta=-0.0088, p=0.6428`), `Tail: 0.136 -> 0.133` (`Delta=-0.0037, p_holm=1.0000`), **`R-THR = 0.990 [0.837, 1.124]`**. Subword buckets: `1_tok` `0.4984 -> 0.5081` (`+2.0%, p_holm=0.7584`), `2_tok` `0.2806 -> 0.2556` (`-8.9%, p_holm=0.7584`), `3plus_tok` `0.1651 -> 0.1538` (`-6.8%, p_holm=0.7482`).
- **LLaDA-8B-Inst (`PopQA Full, n=200`):**
  - **BF16 (verified):** `Head: 0.391 -> 0.371` (`Delta=-0.0200, p=0.3446`), `Tail: 0.102 -> 0.106` (`Delta=+0.0037, p_holm=1.0000`), **`R-THR = 1.092 [0.930, 1.298]`**. Subword buckets: `3plus_tok` `0.0811 -> 0.0693` (`-14.6%, p_holm=1.0000`).
- **Conclusion:** Few-step disproportionally large tail-entity recall collapse at `T=16` was primarily an NF4 quantization degradation on Dream; in native `bf16`, accuracy across `T=64/32/16` is flat (`p_holm=1.0`).

### B. CONFIRMED AND STRENGTHENED IN NATIVE BF16 (Core Paper Problem)
**Post-Training Open-Ended Diversity Collapse & Backward EOS Flood (`FM-2 / FM-4`) is WORSE and MORE CONSISTENT in `bf16`:**
1. **Both Dream-Inst AND LLaDA-Inst collapse cleanly under default `entropy` decoding in `bf16`:**
   - `dream_base_entropy -> dream_inst_entropy` (`n=100`):
     - `VS_0.5`: `3.247 -> 2.359` (now **below** `qwen_inst_ar = 2.811`, whereas NF4 had masked Dream-Inst `entropy` at `3.501`)
     - `Clusters`: `6.50 -> 2.73`
     - `ActLen`: `115.9 -> 12.8`
     - `TruncRate`: `0.033 -> 0.808`, `EarlyEOS%`: `0.004 -> 0.849`
     - `Substantive`: `0.925 -> 0.192`, `BenignRef`: `0.375 -> 0.750`
     - `Q_EarlyEOS (Q1..Q4)`: `[0.001, 0.000, 0.000, 0.002] -> [0.447, 0.147, 0.020, 0.023]`
   - `llada_base_entropy -> llada_inst_entropy` (`n=100`):
     - `VS_0.5`: `3.045 -> 2.397` (**below** `llama_inst_ar = 2.977`)
     - `Clusters`: `5.00 -> 4.07`, `GeoPPL`: `24.76 -> 343.08` (`TinyJunk = 0.142`)
     - `ActLen`: `125.7 -> 30.1`, `TruncRate`: `0.004 -> 0.696`, `EarlyEOS%`: `0.000 -> 0.738`, `Substantive`: `0.954 -> 0.304`
   - `llada_inst_semi_ar` (`n=100`): repairs `ActLen = 74.3`, `GeoPPL = 20.59`, `Substantive = 0.733`, **but still suffers semantic collapse** (`VS_0.5 = 2.328`, `BenignRef = 0.500`).
2. **Few-shot Open-Ended Prompting (`open_fewshot`) fails to prevent EOS flood (`n=30`):**
   - `dream_inst_open_fewshot`: `VS_0.5 = 2.122`, `Clusters = 1.23`, `ActLen = 4.8`, `TruncRate = 0.954`, `Substantive = 0.046`, `GeoPPL = 241.93`.
   - `llada_inst_open_fewshot`: `VS_0.5 = 1.810`, `Clusters = 1.80`, `ActLen = 10.7`, `TruncRate = 0.929`, `Substantive = 0.071`, `GeoPPL = 225.15`.
3. **FM-4 Sampling-Order Mechanism (`fm4_30`, `K=8`):**
   - Confidence-ordered samplers (`entropy`, `maskgit_plus`, `topk_margin`) collapse on both Dream and LLaDA (`VS_0.5`: `2.183–2.719` Dream, `1.813–2.380` LLaDA; `Substantive`: `0.087–0.200` Dream, `0.300–0.325` LLaDA).
   - Random-order `origin` rescues both diversity and multi-answer coverage without changing model weights:
     - `fm4_dream_inst_origin`: `VS_0.5 = 4.507`, `Clusters = 14.40`, `CovQA NormRec@8 = 0.287` (vs `0.212` `entropy`), `ActLen = 55.6`, `GeoPPL = 22.29`, `Substantive = 0.537`.
     - `fm4_llada_inst_origin`: `VS_0.5 = 3.878`, `Clusters = 12.40`, `CovQA NormRec@8 = 0.338` (vs `0.237` `entropy`), `ActLen = 55.5`, `GeoPPL = 22.49`, `Substantive = 0.637`.
4. **Causal Probes (`Probe-1` and `Probe-3` in native `bf16`):**
   - **Probe-1 (`eos_suppress_frac=0.35`) confirms EOS cause & exposes secondary Repetition Trap:**
     - `probe1_dream_maskgit_eos35`: `ActLen = 126.9`, `Trunc = 0.000`, `Substantive = 0.825` (`BenignRef = 0.219`), **but** `4-gram Repeat = 0.153`, `D2 = 0.349`, `GeoPPL = 3.33`, `VS_0.5 = 2.825`.
     - `probe1_llada_entropy_eos35`: `ActLen = 127.5`, `Trunc = 0.000`, `Substantive = 0.900` (`BenignRef = 0.250`), **but** `4-gram Repeat = 0.095`, `D2 = 0.510`, `GeoPPL = 3.81`, `VS_0.5 = 3.419`.
   - **Probe-3 (`alg_temp=1.0`, now working cleanly on BOTH Dream & LLaDA in `bf16`) confirms order-noise trade-off:**
     - `probe3_dream_entropy_algtemp10`: `VS_0.5 = 3.829`, `Clusters = 10.10`, `CovQA NormRec@8 = 0.275`, `D2 = 0.677`, `Rep4 = 0.004`, `GeoPPL = 20.47`, **yet `TruncRate = 0.588` (`ActLen = 39.8`, `Substantive = 0.400`, `EarlyEOS = 0.766`)**.
     - `probe3_llada_entropy_algtemp10`: `VS_0.5 = 3.765`, `Clusters = 10.60`, `CovQA NormRec@8 = 0.275`, `D2 = 0.628`, `Rep4 = 0.002`, `GeoPPL = 37.35`, **yet `TruncRate = 0.463` (`ActLen = 50.9`, `Substantive = 0.525`, `EarlyEOS = 0.669`)**.
5. **AR Calibration (`Qwen-2.5-7B`, `Llama-3.1-8B` in `bf16`):**
   - AR Base -> Inst also loses diversity (`Qwen`: `VS_0.5 = 3.483 -> 2.811`, `CovQA NormRec@8 = 0.229 -> 0.150`, `p_holm=0.1672`; `Llama`: `VS_0.5 = 4.359 -> 2.977`, `CovQA NormRec@8 = 0.329 -> 0.242`, `p_holm=0.0126`), **with `Substantive = 0.996` and `BenignRef = 0.000–0.031`** (no EOS flood or truncation collapse).
   - Importantly, in `bf16`, default diffusion `Inst + entropy` collapses **below** AR `Inst` at `T=0.6` (`Dream 2.359 < Qwen 2.811`; `LLaDA 2.397 < Llama 2.977`), and `origin` / `alg_temp=1.0` recovers well above AR (`3.829–4.507`).
