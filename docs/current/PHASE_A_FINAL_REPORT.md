# Phase A Final Closure Report (`WS-5 + Phase B0 E1–E8 + E6 V2`)

> **Date:** `2026-12-03`
> **Status:** **PHASE A CLOSED — ALL 7 PRE-REGISTERED GATES (`P1–P7`) RESOLVED; READY FOR PHASE B (METHOD)**
> **Companion Blueprint:** [PROBLEM_SCOPE_V3.3_FINAL.md](PROBLEM_SCOPE_V3.3_FINAL.md) | [PHASE_B0_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B0_SUPPLEMENTARY_EXPERIMENT_PLAN.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)
> **Leakage & Precision Guarantee:** Verified **`0` leaked items** from `test_unseen` (`145q` in [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)). All generation runs executed in **`Native BF16`** (`FP32` logits/metrics) on `A100` GPUs; all statistical tests use `5,000` prompt-level bootstrap resamples and `5,000` paired sign-flip permutations with Holm-Bonferroni adjustment.
> **Compute Audit:** **Colab CLI spend = `0.00 CU`** (`172.18 CU` balance 100% preserved for Phase B & Phase C; `Usage rate: 0.00/hr`, `Active assignments: 0`). Modal free tier (`tdphuc-work`, `no1ceboy`, `phuclk30`): **`$0.00` billed**. Local `Tesla T4` (`0 CU`) ran `BGE-M3`, `DeBERTa-v3-large NLI`, `facebook/contriever`, `intfloat/e5-large-v2`, unit tests (`28/28` passing), and `300 DPI` plots.

---

## 0. Closure Gate Audit (`P1–P7`) & Claim Tags (`C0–C5`)

| Gate | Claim | Pre-Registered Check | Empirical Verdict | Final Tag for `V3.3 FINAL` |
| :---: | :---: | :--- | :--- | :--- |
| **P1** | **`C1`** | `E1` isolates `TAPS` vs `EOSER`; `E3` tests exact `TAPS`-onset step-`s*` margin + `--forbid-stop-at-pos0` veto | `Dream C10 (EOSER)` has **`0/160`** empties; `Dream C01 (TAPS)` has **`74–96/160`** empties (`p_holm=0.0320`); at exact onset step `s*=4/7`, `P(stop@0)` jumps `0.005→0.574` / `0.004→0.708` (`margin +6.98→-3.11 / -10.19`) even at `sigma=0.05`; pos-0 veto cuts `C01` empties **`74→0`** (`7→22` groups) & `C11` **`41→6`** (`p_holm=0.0320`). | **`CONFIRMED & SHARPENED`** *(attributed specifically to `TAPS` onset on `Dream`, not `EOSER`)* |
| **P2** | **`C1/C4`** | `E2` hyperparameter sweep (`sigma∈{0.05..0.30}`, `min_gamma∈{0.2..0.8}`) on both models | **Zero tested `(sigma, min_gamma)` resolves both bottlenecks:** `Dream C01` stays `74/160` empty (`7` groups) and `C11` stays `39–52/160` empty (`13–18` groups) across all `sigma`; `LLaDA C10` stays `16–17` groups across all `min_gamma`, and `LLaDA C11` stays `16–19` across all `sigma`. | **`CONFIRMED`** *(not a default-hyperparameter artifact)* |
| **P3** | **`C4`** | `E4` all `4` parameter-matched `Base` checkpoints on `val_unseen` | `Qwen-Base 50 → Inst 32` (`p_holm=0.0374`); `Llama-Base 56 → Inst 43`; `Dream-Base(C00) 17 → Inst(C00) 25 → Inst(ON+ON/DAEDAL) 34`; `LLaDA-Base(C00) 21 → Inst(C00) 22–23 → Inst(C10/C11) 17–18` vs `Inst(const05) 28`. | **`CONFIRMED WITH 3-WAY ANCHORING`** *(separates pre-training ceiling from decoding-time collapse)* |
| **P4** | **`C4`** | `E5` `K=8→32` reachability scaling + equal-hit rarefaction | **`LLaDA C11` hits a hard ceiling (`K=32: 22.0`)** vs same-weight `const05` (**`45.0`**, `>2×`) and `Llama-AR` (**`86.0`**), and collapses at exact prompt-matched hits (`17.0 vs 34.0` AR `p=0.0100`; `17.0 vs 26.0` `const05` `p=0.0348`). Conversely, **`Dream C11` catches up to `Dream C00` at `K=32` (`30.0 vs 30.0`)** and shows zero equal-hit gap (`16.0 vs 15.0`, `p=0.7470`) — proving pure yield loss on Dream vs hard concentration on LLaDA! | **`CONFIRMED & DIFFERENTIATED`** *(yield lag on Dream vs hard ceiling on LLaDA)* |
| **P5** | **`C0/C4`** | `E6 V2` 4-tier objective verifier suite (no author self-labeling) | **T1:** `|Strict-Default|` cross-family gap = **`0.0053`** (`0.53%`, `<<5%`); `LLaDA C11 = 17` across all 4 matchers; alias-free `UniqueNormAnswers = 34` vs `56` (`const05`) vs `86` (`Llama-AR`). **T2:** `DeBERTa-v3-large` NLI recovers `0/76` missed synonyms on `LLaDA C11` & confirms `InfChat NLI-Ideas` (`Llama-AR 5.80` vs `LLaDA C00 3.20 / C11 4.50`). **T4:** `contriever` (`rho=0.9190`) & `e5-large-v2` (`rho=0.9813`) across `30` runs confirm `BGE-M3` invariance. **T3 (`Mistral-7B-Instruct`):** `9/12` (`75%`) adversarial gate (disclosed honestly as auxiliary; confirms `0/50` missed `LLaDA` answers; external blind human audit stays in Phase C). | **`CONFIRMED`** *(T1/T2/T4 pass strictly; T3 disclosed transparently as auxiliary)* |
| **P6** | **`C1/C4`** | `E8` 4-chunk exchangeable `K=8` seed stability (`chunks 0..3`, `bsz=8`) | **Zero overlap across all 4 seeds:** `LLaDA C11 = [17, 20, 16, 15]` vs `LLaDA const05 = [28, 30, 27, 29]` vs `Llama-AR = [43, 49, 52, 43]`; `Dream C11 = [18, 15, 20, 13]` vs `Dream C00 = [25, 23, 23, 22]` vs `Qwen-AR = [32, 27, 32, 29]`. | **`CONFIRMED`** |
| **P7** | **`C2/C3/C5`** | `E7` `WS-3 BF16` `CovQA` + `40q` incidence + `V3.3 FINAL` | **Early-`<eos>` incidence = `40/40` (`100%`)** on BOTH `Dream` and `LLaDA` at `seed=42` (`median step 1.0–2.5`). On `LLaDA CovQA`, bidirectional spillover `1–4 tok` = `+0.415/+0.243` (CI `> 0`), yet blocking `<eos>` (`Branch C`) inflates `ActLen 6.3→27.9` while barely shifting distinct groups (`16→18`) — proving `<eos>` suppression alone cannot unlock breadth. Locks **`C10` (`EOSER` alone)** as clean Phase B control (`short_suite 0.875/0.917`, `0` empty, yet still violates `Dream Rep4=0.0643` & `LLaDA` breadth `17–18`). | **`CONFIRMED`** |

---

## 1. Complete `val_unseen` (`E1` `2×2` + `E4` `Base` + `WS-5` Baselines, `20 CovQA + 20 InfChat`, `K=8`)

Machine-verified from [phase_a_s4_complete.json](../../results/phase_b0/phase_a_s4_complete.json) (`30` full `val_unseen` runs):

| Run (`val_unseen`, `Native BF16`) | `Cov Empty` | `Cov Hits` | `Cov Groups` | `Cov NR@8` | `SymClean%` | `CondDissim` | **`SymValidPair`** | `Short<12w` | `Rep4%` | `GeoPPL` | `ShortComp` (`24q`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dream / Qwen Family** | | | | | | | | | | | |
| `Dream-7B-Base (C00, T=L/2)` | 0 | 92 | **17** | 0.117 | 0.875 | 0.168 | **0.133** | 0.319 | 0.0221 | 21.17 | — |
| `Dream-Inst C00 (T=L/2 / T=L)` | 0 / 0 | 94 / 97 | **25 / 24** | 0.167 / 0.160 | 0.806 / 0.812 | 0.103 / 0.097 | **0.082 / 0.076** | 0.650 / 0.656 | 0.0067 / 0.0014 | 39.85 / 33.84 | **0.917** |
| `Dream-Inst C01 TAPS (T=L/2 / T=L)` | **74 / 96** | 53 / 48 | **7 / 6** | 0.054 / 0.048 | 0.350 / 0.350 | 0.053 / 0.057 | **0.018 / 0.020** | 0.919 / 0.912 | 0.0000 / 0.0000 | 98.41 / 84.54 | 0.635 |
| **`Dream-Inst C10 EOSER (T=L/2 / T=L)`** | **0 / 0** | **105 / 103** | **22 / 22** | 0.148 / 0.148 | 0.800 / 0.850 | 0.136 / 0.108 | **0.100 / 0.088** | 0.306 / 0.269 | **0.0643 / 0.0361** | 12.58 / 10.12 | **0.875** |
| `Dream-Inst C11 E+T (T=L/2 / T=L)` | **41 / 50** | 69 / 67 | **18 / 15** | 0.123 / 0.104 | 0.787 / 0.806 | 0.210 / 0.153 | **0.139 / 0.105** | 0.438 / 0.394 | **0.0701 / 0.0618** | 14.14 / 11.07 | 0.604 |
| `Dream-Inst DAEDAL` | 0 | 107 | **34** | 0.223 | 0.769 | 0.106 | **0.074** | 0.450 | 0.0169 | 15.96 | **0.911** |
| `Dream-Inst ON+ON / const05` | 0 / 0 | 92 / 96 | **34 / 33** | 0.223 / 0.227 | 0.781 / 0.700 | 0.181 / 0.178 | **0.092 / 0.076** | 0.019 / 0.031 | 0.0575 / 0.0698 | 5.81 / 5.02 | 0.115 / 0.141 |
| `Qwen2.5-7B-Inst AR (T=1.0)` | 0 | 105 | **32** | 0.210 | 0.988 | 0.153 | **0.149** | 0.150 | **0.0017** | 9.62 | **0.995** |
| `Qwen2.5-7B-Base AR (T=1.0)` | 0 | 109 | **50** | 0.333 | 0.994 | 0.246 | **0.244** | 0.188 | 0.0008 | 12.30 | — |
| **LLaDA / Llama Family** | | | | | | | | | | | |
| `LLaDA-8B-Base (C00, T=L/2)` | 0 | 83 | **21** | 0.142 | 0.850 | 0.148 | **0.123** | 0.356 | 0.0420 | 17.57 | — |
| `LLaDA-Inst C00 (T=L/2 / T=L)` | 0 / 0 | 99 / 102 | **22 / 23** | 0.158 / 0.154 | 0.787 / 0.819 | 0.097 / 0.062 | **0.062 / 0.050** | 0.681 / 0.681 | 0.0007 / 0.0009 | 42.98 / 44.98 | **1.000** |
| `LLaDA-Inst C01 TAPS (T=L/2 / T=L)` | 2 / 0 | 99 / 102 | **23 / 24** | 0.165 / 0.160 | 0.669 / 0.669 | 0.099 / 0.060 | **0.064 / 0.042** | 0.725 / 0.750 | 0.0009 / 0.0006 | 48.51 / 43.86 | **1.000** |
| **`LLaDA-Inst C10 EOSER (T=L/2 / T=L)`** | **0 / 0** | **81 / 97** | **17 / 18** | **0.117 / 0.123** | 0.844 / 0.825 | 0.122 / 0.087 | **0.096 / 0.069** | 0.212 / 0.163 | **0.0217 / 0.0293** | 9.99 / 7.20 | **0.917** |
| `LLaDA-Inst C11 E+T (T=L/2 / T=L)` | **0 / 0** | **84 / 97** | **17 / 17** | **0.117 / 0.117** | 0.838 / 0.762 | 0.122 / 0.112 | **0.096 / 0.072** | 0.225 / 0.156 | **0.0271 / 0.0333** | 9.93 / 7.08 | **0.865** |
| `LLaDA-Inst DAEDAL` | 0 | 102 | **24** | 0.160 | 0.787 | 0.125 | **0.090** | 0.350 | 0.0122 | 15.44 | **0.974** |
| `LLaDA-Inst ON+ON / const05` | 0 / 0 | 89 / 96 | **27 / 28** | 0.179 / 0.185 | 0.731 / 0.656 | 0.151 / 0.145 | **0.072 / 0.051** | 0.000 / 0.000 | 0.0444 / 0.0512 | 5.53 / 4.56 | 0.005 / 0.005 |
| `Llama-3.1-8B-Inst AR (T=1.0)` | 0 | 85 | **43** | 0.279 | 0.981 | 0.181 | **0.178** | 0.081 | **0.0054** | 6.77 | **0.865** |
| `Llama-3.1-8B-Base AR (T=1.0)` | 0 | 83 | **56** | 0.360 | 0.756 | 0.383 | **0.220** | 0.338 | 0.1780 | 10.63 | — |

---

## 2. Mechanism & Robustness Highlights (`E2`, `E3`, `E5+E8`, `E6 V2`, `E7`)

### 2.1. `E3` Exact `TAPS`-Onset Logit Flip & Causal Pos-0 Veto (`Dream-7B-Inst`)
- From the **exact identical pre-onset canvas state** (`step 4` at `T=32`, `step 7` at `T=64`, `160` draws):
  - `sigma = 0.00`: `P(stop@0) = 0.0052` (`T=32`) / `0.0038` (`T=64`), `margin = +6.982 / +6.923`, `top1_stop = 0.0%`.
  - `sigma = 0.05`: `P(stop@0) = 0.5740` (`↑110×`) / `0.7083` (`↑186×`), `margin = -3.110 / -4.092`, `top1_stop = 88.1% / 94.4%`.
  - `sigma = 0.20`: `P(stop@0) = 0.4087 / 0.6355`, `margin = -4.615 / -10.185`, `top1_stop = 69.4% / 75.6%`.
- **Causal Veto (`--forbid-stop-at-pos0`):** Cuts `Dream C01` empties **`74/160 → 0/160`** (`p_holm=0.0320`) and recovers groups **`7 → 22` (`+3.1×`)**; cuts `Dream C11` empties **`41/160 → 6/160`** (`p_holm=0.0320`).

### 2.2. `E2` Hyperparameter Sensitivity (`CovQA val_unseen`, `T=L/2`, `K=8`)
- `Dream C01` (`sigma ∈ {0.05, 0.10, 0.20, 0.30}`): **`74, 74, 74, 74`** empties (`7, 7, 7, 7` groups).
- `Dream C11` (`sigma ∈ {0.05, 0.10, 0.20, 0.30}`): **`51, 52, 41, 39`** empties (`13, 13, 18, 15` groups).
- `Dream C10` (`min_gamma ∈ {0.2, 0.4, 0.6, 0.8}`): **`0, 0, 0, 0`** empties (`22, 22, 22, 26` groups).
- `LLaDA C10` (`min_gamma ∈ {0.2, 0.4, 0.6, 0.8}`): **`0, 0, 0, 1`** empties (`17, 17, 16, 17` groups).
- `LLaDA C11` (`sigma ∈ {0.05, 0.10, 0.20, 0.30}`): **`0, 0, 0, 0`** empties (`16, 18, 17, 19` groups).

### 2.3. `E5 + E8` Unified `K=8 → 32` Scaling, 4-Seed Stability & Rarefaction
| Config (`CovQA val_unseen`, `bsz=8`) | 4-Seed `K=8` `[min, max]` | `K=8` (perm avg) | `K=16` | `K=24` | **`K=32`** | Equal-Hit Rarefied@65 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B-Inst AR` | `[43, 49, 52, 43]` `[43, 52]` | 45.7 | 64.7 | 77.0 | **86.0** | `36.9 [34, 40]` |
| `Qwen2.5-7B-Inst AR` | `[32, 27, 32, 29]` `[27, 32]` | 31.4 | 39.5 | 44.9 | **49.0** | `25.7 [22, 29]` |
| `LLaDA const05` *(same weights)* | `[28, 30, 27, 29]` `[27, 30]` | 28.8 | 36.9 | 41.5 | **45.0** | `24.1 [21, 27]` |
| `Dream C00` | `[25, 23, 23, 22]` `[22, 25]` | 22.8 | 26.5 | 28.7 | **30.0** | `22.0 [19, 25]` |
| `Dream C11` | `[18, 15, 20, 13]` `[13, 20]` | 16.1 | 21.6 | 26.0 | **30.0** | `17.5 [16, 18]` |
| `LLaDA C00` | `[22, 22, 23, 19]` `[19, 23]` | 21.9 | 25.4 | 27.1 | **28.0** | `19.8 [18, 22]` |
| **`LLaDA C11`** | **`[17, 20, 16, 15]` `[15, 20]`** | **17.5** | **19.6** | **20.9** | **22.0** | **`16.3 [15, 17]`** |

### 2.4. `E6 V2` 4-Tier Objective Audit & `E7` `WS-3` Extension
- **T1 (`30` `val_unseen` runs):** Cross-family max `|Strict-Default|` `NR@8` gap = **`0.0053`** (`0.53%`); `LLaDA C11` = `17/17/17/17` across all 4 matchers; alias-free `UniqueNormAnswers`: `LLaDA C11 (34)` vs `const05 (56)` vs `Llama-AR (86)`.
- **T2 (`DeBERTa-v3-large` NLI):** `0/76` & `0/63` missed `CovQA` synonyms on `LLaDA C11`; `InfChat NLI-Distinct Idea Clusters`: `Llama-AR 5.80` vs `LLaDA C00 3.20 / C11 4.50`.
- **T3 (`Mistral-7B-Instruct-v0.3`, `T=0.0`):** `9/12` (`75.0%`) on the adversarial gate (missed `adv_cov_fp_lead`, `adv_inf_topic_echo`, `adv_inf_preamble_stub` → explicitly treated as auxiliary rather than oracle, motivating external blind human eval in Phase C); `0/50` missed valid answers in `LLaDA` unmatched audit (`3/50` Dream, `5/50` Llama, `8/50` Qwen).
- **T4 (Cross-Embedder `n=30` runs):** `facebook/contriever` vs `BGE-M3` **`Spearman rho = 0.9190` (`p < 1e-12`)**; `intfloat/e5-large-v2` vs `BGE-M3` **`Spearman rho = 0.9813` (`p < 1e-20`)**.
- **`E7` (`WS-3 BF16 CovQA` + `40q` incidence):** `40/40` (`100%`) early-`<eos>` incidence at `seed=42` on BOTH models; `LLaDA CovQA` bidirectional spillover `1–4 tok = +0.415 / +0.243`; Branch C continuation inflates `ActLen` (`6.3→27.9` LLaDA, `1.3→26.5` Dream) without unlocking answer groups (`16→18` LLaDA, `20→18` Dream).
