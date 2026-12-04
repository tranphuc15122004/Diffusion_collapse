# Which Answers Remain Reachable? Decoding-Time Homogenization in Diffusion Language Models (`V3.2 — Paper-Ready Blueprint`)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Document Role:** Complete, publication-grade blueprint for the **Analysis Half (Sections 1–3, Completed)** and the **Method Framing & Gate Specification (Sections 4–6, Ready for Phase B → Phase C)**.
> **Status (`2026-12-03`):** Diagnosis and `2×2` falsification experiments completed (`Native BF16` on `A100` GPUs; `$0.00` Modal billed). Prespecified `State 4` trigger met on `Dream-7B-Inst`; Phase B authorized as a bounded mechanism/method pilot; held-out test set (`145` prompts) remains untouched.
> **Companion Records:** [PHASE_A5_WS5_REPORT.md](PHASE_A5_WS5_REPORT.md) | [CODEX_GPT62_ASTRA_REVIEW_V32.md](CODEX_GPT62_ASTRA_REVIEW_V32.md) | [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md) | [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)

---

## Abstract (Draft for ACL 2027 Special Theme)

When an instruction-tuned language model is asked the same question multiple times, how many genuinely different, valid answers remain reachable? While output homogenization in autoregressive (AR) models is often linked to post-training weight updates, discrete diffusion language models (dLLMs) can also lose answer breadth *at decoding time with fixed weights* through two decisions: **when to stop** (`<eos>` commitment) and **in what order to unmask tokens**. We evaluate two instruction-tuned dLLMs (`Dream-7B-Inst`, `LLaDA-8B-Inst`), their parameter-matched `Base` checkpoints, and AR reference models (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`) symmetrically across `K=8` independent draws per prompt, separating **usable-answer yield** (whether outputs are valid and non-empty) from **within-valid concentration** (whether valid outputs keep repeating the same answers). Even combining recent 2025–2026 inference fixes (`EOSER + TAPS`) fails to resolve both bottlenecks on unseen prompts: on `Dream-7B-Inst`, `41–50/160` multi-answer draws terminate immediately as empty outputs and short-answer compliance drops to `0.604` (`0.995` AR); on `LLaDA-8B-Inst`, outputs are non-empty and frequently correct (`84–97/160` valid hits), yet collapse onto only **`17` distinct answer groups** — far below both identical-weight `LLaDA` samplers (`27–28` groups) and `Llama-3.1-8B-Inst` (`43` groups). Matched-state causal interventions (`15/15` prompts on both models) prove that committing one early stop token spills over bidirectionally to neighboring positions, yet blocking stop tokens alone triggers repetition and short-answer overshoot, whereas stochastic unmasking order separately unlocks answer breadth. Together, our findings show that restoring reachable diversity in dLLMs requires pairing **state-aware stopping** with **non-corrupting order exploration** at matched compute.

---

## 1. Introduction & Conceptual Overview *(Paper §1)*

### 1.1. Why Decoding-Time Reachability Matters for ACL 2027
A central concern of the ACL 2027 Special Theme (*Homogenization and Knowledge Collapse in LLMs*) is whether deployed models narrow the set of valid ideas and factual answers accessible to users across repeated queries. Recent studies on autoregressive (AR) models (e.g., `OLMo 3`, `arXiv:2604.16027`) separate overall diversity shrinkage into loss of valid format/answers versus residual concentration among valid responses after post-training alignment.

Discrete diffusion language models (dLLMs) — such as **Dream-7B-Inst** and **LLaDA-8B-Inst** — generate text differently from left-to-right AR transformers: starting from a canvas of `[MASK]` tokens, an iterative sampler unmasks subsets of positions across $T$ denoising steps. Because intermediate positions can influence both left and right neighbors simultaneously, **two distinct decoding choices govern which answers emerge across $K$ independent runs from identical checkpoint weights**:

```mermaid
flowchart LR
    M["Fixed Post-Trained dLLM (Dream-7B-Inst, LLaDA-8B-Inst)"] --> B1["Bottleneck 1: When to Stop (Usable-Answer Yield)"]
    B1 -- "Default Decoding or Prompt Noise Only" --> F1["Pos-0 <eos> Empties & Premature Stubs (Dream: 41-50/160 empty, 39%-65% <12w open)"]
    B1 -- "Blind Fixed <eos> Blocking" --> F2["Short-Prompt Overshoot & 4-Gram Loops (Short Compliance 0.005-0.141, Rep4 4.4%-7.0%)"]
    B1 -- "Clean Usable Yield Achieved (LLaDA EOSER+TAPS)" --> B2["Bottleneck 2: What Order to Commit (Within-Valid Concentration)"]
    B2 -- "Deterministic Confidence Ordering" --> F3["84-97/160 Valid Hits Reach Only 17 Distinct Answer Groups vs. 43 for Llama-AR"]
    B2 -- "Proposed Phase B Target (Matched Compute)" --> G["Target: Broad Answer & Idea Reachability (High Valid Diversity & CovQA Breadth) + Rep4 < 2% + Short Compliance >= 85%"]
```

### 1.2. Central Research Question & Explicit Claim Boundaries

> **Central Research Question.** *At a fixed checkpoint and sampling budget, how do decoding-time commitment decisions affect the range of useful answers across repeated independent generations, and when does semantic concentration persist among valid responses?*

To keep the paper sharp, verifiable, and faithful to empirical evidence, we lock four explicit boundaries:
1. **Fixed-Weights Scope:** We isolate decoding-time rules (`termination control` and `token commitment order`) at fixed post-trained weights under independent `i.i.d.` single-sample generation (`K=8` draws per prompt, `seed=42`, full-length budget $T=L$ and parallel half-budget $T=L/2$).
2. **Pre-Training vs. Decoding Separation (Three-Way Anchoring):** Because `LLaDA-8B` and `Llama-3.1-8B` are pretrained from scratch on different corpora (and indeed `pilot 30q` shows `Llama-3.1-8B-Base` reaches `77` distinct `CovQA` groups vs. `46` for `LLaDA-8B-Base`), we **never** attribute cross-family `LLaDA` vs. `Llama-3.1` differences solely to decoding. Instead, every post-trained dLLM sampler is anchored three ways: (a) against alternative samplers on the **exact same `Instruct` checkpoint weights**, (b) against its own **parameter- and pre-training-matched `Base` checkpoint** (`Dream-7B-Base`, `LLaDA-8B-Base`), and (c) against `Qwen2.5-7B` (`Base`/`Instruct`) and `Llama-3.1-8B` (`Base`/`Instruct`) AR references (`T=1.0`). We make no sweeping claim that all AR models lose diversity in weights while all dLLMs preserve it (cf. `OLMo 3`, `arXiv:2604.16027`).
3. **No Batch Coupling & No Formal Impossibility Rhetoric:** We evaluate strict `i.i.d.` single-sample decoding (unlike batch-coupled peer repulsion in `Self-Repulsive` sampling, `2609.39560`) and frame observed failures purely as empirical evidence across tested samplers rather than claiming an impossibility theorem.
4. **Strict Leak-Free Split Governance ([SPLIT_MANIFEST.json](SPLIT_MANIFEST.json), `445` Frozen Prompts):** Screening uses `dev_touched`; method falsification uses `val_unseen` (`20` open-ended + `20` multi-answer) and `short_suite` (`24` short-constraint prompts); **`test_unseen` (`95` multi-answer + `50` open-ended = `145` prompts) remains 100% untouched** for final held-out confirmation alongside blind dual-annotator human evaluation.

### 1.3. Four Calibrated Paper Contributions
- **C1 — Symmetric Yield-vs-Concentration Framework:** Eliminates an asymmetric trajectory bug that previously penalized short valid dLLM responses relative to AR strings, decomposes prompt-level valid diversity into usable yield and conditional spread, and demonstrates on unseen questions that high answer hit rate (`84–97/160`) can coexist with `2.5×` narrower answer-group coverage (`17` vs. `43`).
- **C2 — Comprehensive Empirical Evaluation of 2025–2026 Inference Samplers:** Benchmarks confidence decoding, block semi-AR, `TPP`, `EGI`, `DAEDAL` (ICLR 2026), `EOSER` & `ASS`, `TAPS` (NeurIPS 2026), `EOSER + TAPS`, time-invariant hard `<eos>` blocking, and left-to-right parallel decoding across open-ended, multi-answer, and short-constraint prompts with explicit NFE cost accounting.
- **C3 — Matched-State Bidirectional `<eos>` Causal Interventions & Recovery Mechanisms:** Quantifies step-1 bidirectional `<eos>` probability propagation (`15/15` prompts in native `BF16` on both architectures), proves via `n=60` continuation rollouts why stop-blocking alone causes cutoffs and repetition, and isolates state-dependent termination vs. commitment-order exploration in a bounded Phase B test.
- **C4 — Held-Out Test Confirmation (`145` Prompts) & Set-Level Human Idea Audit *(Phase C)*:** Evaluates whether automated breadth improvements deliver genuinely distinct, complete, and factually accurate ideas to blind human readers on untouched prompts.

---

## 2. Symmetric Evaluation Protocol *(Paper §2)*

Standard decoding benchmarks often misdiagnose diversity because naive metrics hide two opposite evaluation traps:

| Hidden Measurement Trap Found in Audit | Symmetric Protocol Solution (`src/metrics/`) |
| :--- | :--- |
| **Trap A — Asymmetric Trajectory Penalty:** Earlier scripts read active generation length (`act_len`) from saved dLLM trajectories to mark outputs `<16` tokens as `truncated_stub`, while AR runs lacked trajectories and had identical strings marked `substantive` (e.g., `"Best Health Tips for Busy People"`). | All clean/validity labels depend **strictly on normalized output text** identically across AR and dLLMs (`SymClean%`: non-refusal, $\ge 3$ words, 4-gram repetition fraction `< 0.05`). |
| **Trap B — Unfulfilled-Stub Inflation & Embedding Blind Spots:** Under text-only rules without completeness checks, `EGI (OFF)` scores `0.261` raw `SymValidPair` despite `47.5%` outputs `< 12` words (often empty preambles like *"Here is your story..."*). Conversely, `BGE-M3` prompt-response cosine passes a synthetic topic-echo (`0.8173`) and numeric-entity flip (`0.6787`) relative to an off-topic text (`0.3330`). | Compute prompt-level `SymValidPair` ($D_q = F_q \cdot d_q$, decomposed into `ValidPairFrac` $F_q$ and common-support `CondDissim` $d_q$, plus `SymVS m=4` and `n_common`) **jointly** with: (1) `<12`-word rates on elaborative prompts, (2) a programmatic **Short-Answer Constraint Suite (`24` prompts)** enforcing right-to-stop, (3) **CoverageQA Valid Hits vs. Distinct Answer Groups**, and (4) **blind human completeness/idea audits** in Phase C. |

All summary statistics resample strictly at the **prompt level** (never treating $K=8$ draws or $\binom{8}{2}=28$ pairs as independent observations), using `5,000` bootstrap resamples and `5,000` paired sign-flip permutations with Holm-Bonferroni correction (`p_Holm < 0.0002` when `0/5,000` permutations exceed observed differences). We report `Prompt-Macro GeoPPL` (`Mistral-7B-v0.3`), `Distinct-2`, `EarlyPunctCut (prose, words < 60)`, `BGE-M3 Prompt–Response Alignment`, and **run-average NFE** alongside per-dataset token budgets (`CoverageQA`: `64` full / `32` half; `InfChat`: `128` full / `64` half).

---

## 3. Empirical Analysis & Four Core Findings *(Paper §3 — Completed)*

### Finding 1 — Usable Answer Yield Does Not Equal Answer Reachability

Evaluating unseen `CoverageQA` questions (`20` prompts × `8` draws = `160` draws) exposes two starkly different failure signatures across `Dream-7B-Inst` and `LLaDA-8B-Inst` (Figure 1, Table 1):

![Figure 1: Usable Yield vs. Answer Reachability](./figures/fig1_yield_vs_reachability.png)

| Model & Decoding Configuration (`val_unseen`, `20` CovQA) | Empty / 160 (`pos-0 <eos>`) | Valid Matched Hits / 160 | Distinct Answer Groups | `NormRecall@8` | Primary Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Dream-7B` `DAEDAL` / `Hard ON+ON` / `Hard const05` *(same weights)* | `0` (`0`) | `107` / `92` / `96` | **`34` / `34` / `33`** | `0.223–0.227` | **Same-weight ceiling** (exceeds `Qwen-AR`, yet `ON+ON`/`const05` break `short_suite`) |
| `Dream-7B` `Explicit LTR` (`T=L/2`) *(same weights)* | `0` (`0`) | `105` | `29` | `0.192` | Preserves QA spread, loops on open text (`Rep4=0.059`) |
| `Dream-7B` Default (`maskgit+`, `T=L/2`) | `0` (`0`) | `94` | `25` | `0.167` | Clean yield on QA, fails open-ended length (`65.0%` `<12w`) |
| `Dream-7B` `EOSER+TAPS` (`T=L/2`) | **`41` (`41`)** | `69` | **`18`** | `0.123` | **Yield loss:** 25.6% draws commit stop token `151643` at pos 0 (`p_Holm=0.0880` vs AR) |
| `Dream-7B` `EOSER+TAPS` (`T=L`) | **`50` (`49`)** | `67` | **`15`** | `0.104` | **Yield loss:** 31.3% empty pos-0 `<eos>` draws (`p_Holm=0.0432` vs AR) |
| `Qwen2.5-7B-Inst` AR Reference (`T=1.0`) | `0` (`0`) | `105` | `32` | `0.210` | Reference AR yield & answer breadth |
| `LLaDA-8B` `Hard const05` (`T=L`) / `Hard ON+ON` (`T=L/2`) *(same weights)* | `0` (`0`) | `96` / `89` | **`28` / `27`** | `0.185 / 0.179` | **Same-weight ceiling (`+65%` vs `17`)**, yet destroys `short_suite` (`0.005`) |
| `LLaDA-8B` `DAEDAL` / `Explicit LTR` (`T=L/2`) *(same weights)* | `0` (`0`) | `102` / `74` | `24` / `23` | `0.160 / 0.154` | Intermediate breadth at same weights |
| `LLaDA-8B` Default (`maskgit+`, `T=L/2`) | `0` (`0`) | `99` | `22` | `0.158` | High valid hits, moderate group concentration |
| **`LLaDA-8B` `EOSER+TAPS` (`T=L/2`)** | **`0` (`0`)** | **`84`** | **`17`** | **`0.117`** | **Matches `Llama-AR` hits (`84` vs `85`), yet trails both `const05` (`28`) & AR (`43`)** |
| **`LLaDA-8B` `EOSER+TAPS` (`T=L`)** | **`0` (`0`)** | **`97`** | **`17`** | **`0.117`** | **Exceeds `Llama-AR` hits (`97` vs `85`), still trapped at `17` vs `28` (same-weight) / `43` (AR)** |
| `Llama-3.1-8B-Inst` AR Reference (`T=1.0`) | `0` (`0`) | **`85`** | **`43`** | **`0.279`** | High answer pluralism (`43` distinct groups from `85` valid hits) |

#### Table 1B — Pre-Training Baseline Separation (`pilot 30q`, `30` CovQA × `K=8` = `240` Draws)
Comparing parameter-matched **`Base` vs. `Instruct`** models on `pilot 30q` (`BF16`, `results/phase_a_bf16/all_runs/`) confirms why both **within-checkpoint** and **`Base`-checkpoint** anchors are essential alongside AR references:

| Model Pair (`pilot 30q`, `240` Draws) | `Base` Hits → `Inst` Hits | `Base` Distinct Groups → `Inst` (`entropy`) | `Base` → `Inst` `NormRecall@8` | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `Dream-7B` (`Base` → `Inst`) | `152 → 152` | **`41 → 35`** | `0.175 → 0.146` | Default `Inst` loses 6 distinct groups (`-15%`) even at equal `152` hits |
| `Qwen2.5-7B` AR (`Base` → `Inst T=1.0`) | `180 → 187` | `55 → 45` | `0.229 → 0.196` | Both `Dream-Base` (`41`) and `Qwen-Base` (`55`) show moderate post-training drop under default decoding |
| `LLaDA-8B` (`Base` → `Inst`) | `154 → 160` | **`46 → 36`** | `0.192 → 0.150` | **`LLaDA-Inst` loses 10 distinct groups (`-22%`) vs. its own `Base`** despite *more* hits (`160` vs `154`) |
| `Llama-3.1-8B` AR (`Base` → `Inst T=1.0`) | `177 → 171` | `77 → 80` | `0.329 → 0.338` | `Llama-Base` starts higher (`77` vs `46`), proving cross-family gaps mix pre-training + decoding unless anchored on `LLaDA-Base` & same-weight samplers |

Accordingly, `Dream-7B-Base`, `LLaDA-8B-Base`, `Qwen2.5-7B-Base`, and `Llama-3.1-8B-Base` are added on `val_unseen` in `Step B0` and on `test_unseen` in `Phase C`.

This exact dichotomy mirrors open-ended generation (`INFINITY-CHAT100`):
- **Yield-driven homogenization (`Dream` `entropy`, `pilot 30q`):** Valid diversity drops (`0.089 vs 0.143` AR, `p_Holm=0.0108`) almost entirely via reduced clean pair yield (`ValidPairFrac 0.613 vs 0.957`, `p_Holm=0.0032`), whereas conditional diversity among clean pairs matches (`0.150 vs 0.150`, `n=20`, `p_Holm=1.0`).
- **Concentration-driven homogenization (`LLaDA` `Semi-AR B=32` & `EOSER+TAPS`):** Even when cleanliness is high (`SymClean% = 0.850` on `Semi-AR B=32`, `pilot 30q`), `CondDissim` lags severely (`0.084 vs 0.156` AR, `n=27`, `p_Holm < 0.0001`). Crucially, on unseen `val_unseen`, **`LLaDA` `EOSER+TAPS` (`T=L`) exhibits persistent within-valid concentration (`CondDissim = 0.112 vs 0.193` AR across `n=18` common prompts, `p_Holm=0.0208`)**, matching the `17` vs. `43` answer-group gap.

### Finding 2 — Bidirectional `<eos>` Spillover Explains Early Stopping, Yet Blocking `<eos>` Alone Fails

To test causal spillover cleanly in native `BF16`, we select matched early denoising states containing a `<eos>` candidate (`entropy`, `15/15` forked prompts on both `Dream-7B-Inst` and `LLaDA-8B-Inst`) and intervene at the exact same canvas and position $i^*$: forcing `<eos>` (**Branch A**), leaving $i^*$ masked (**Branch B**), or forcing an unrelated lexical non-punctuation token (**Branch C**). Figure 2 summarizes both single-step sensitivity and downstream `n=60` continuation rollouts:

![Figure 2: Bidirectional Causal Stop Spillover and Continuation Rollouts](./figures/fig2_causal_eos_spillover.png)

- **Step-1 Bidirectional Propagation:** Committing `<eos>` at $i^*$ immediately increases next-step `<eos>` probability on masked tokens in **both directions**, strongest at nearby distances (`1–4` Prefix/Suffix `A–B`: **`+0.522 / +0.563`** Dream; **`+0.224 / +0.274`** LLaDA) and decaying toward zero at long range (`LLaDA` Prefix `>64`: `+0.0008 [-0.0003, +0.0023]`).
- **Why Stop-Blocking Alone Does Not Solve the Problem (`n=60` Rollouts):** Switching Branch `A -> C` removes `<12`-word early stops (`0.667 -> 0.000` Dream; `0.550 -> 0.000` LLaDA; active length `15.5 -> 76.2` / `35.0 -> 92.0`), **yet** drives prose cutoff flags sharply up (`0.000 -> 0.283` Dream; `0.067 -> 0.500` LLaDA, partially reflecting `128`-token canvas caps) and raises LLaDA 4-gram repetition by an order of magnitude (`0.0044 -> 0.0473`).

### Finding 3 — Existing 2025–2026 Inference Baselines Leave an Unresolved Gap on Unseen Prompts

Testing representative 2025–2026 decoding baselines under unified `val_unseen` (`40` prompts) and `short_suite` (`24` verifiable short-answer constraints) demonstrates why no single tested inference strategy passes all requirements simultaneously (Figure 3, Table 2):

![Figure 3: Empirical Landscape Across 2025–2026 Inference Samplers](./figures/fig3_baseline_landscape.png)

| Configuration (`val_unseen` & `Short Suite`) | Open `SymValidPair` (`Dream / LLaDA`) | Open `Mean Rep4` (`Dream / LLaDA`) | Open `Short<12w` (`Dream / LLaDA`) | `CovQA NormRecall` (`Dream / LLaDA`) | `Short Suite Compliance` (`Dream / LLaDA`) | Verified Failure / Limitation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`AR Reference` (`Qwen` / `Llama`, `T=1.0`)** | **0.149 / 0.178** | **0.002 / 0.005** | 0.150 / 0.081 | **0.210 / 0.279** | **0.995 / 0.865** | Reference balance across all metrics |
| **`Default Confidence` (`maskgit+`, `T=L/2`)** | 0.082 / 0.062 | 0.007 / 0.001 | **0.650 / 0.681** | 0.167 / 0.158 | **0.917 / 1.000** | Heavy premature short stubs on open prompts |
| **`Combined EOSER+TAPS` (`T=L/2`)** | 0.139 / 0.096 | **0.070 / 0.027** | **0.438** / 0.225 | **0.123 / 0.117** | **0.604** / 0.865 | **Triggers `State 4` on Dream** (`Rep4` CI `[0.033, 0.115]`, `Short` `[0.422, 0.771]`); LLaDA stays `17` vs `43` groups |
| **`Combined EOSER+TAPS` (`T=L`)** | 0.105 / **0.072** | **0.062 / 0.033** | **0.394** / 0.156 | **0.104 / 0.117** | — | Dream `Rep4` `[0.032, 0.098]` & `50/160` empty CovQA; LLaDA trails AR `SymValidPair` (`p_Holm<0.0002`) |
| **`Hard Block ON+ON` (`T=L/2`)** | 0.092 / 0.072 | **0.058 / 0.044** | 0.019 / 0.000 | 0.223 / 0.179 | **0.115 / 0.005** | Destroys short compliance (`88%–98%` overshoot) & violates `Rep4 < 0.02` |
| **`Hard Block const05` (`T=L`)** | 0.076 / 0.051 | **0.070 / 0.051** | 0.031 / 0.000 | 0.227 / 0.185 | **0.141 / 0.005** | Same severe short-answer overshoot (`85%–99%`) & `Rep4` breach |
| **`DAEDAL` (`ICLR'26`, `49.8 / 43.6` Mean NFE)** | **0.074 / 0.090** | 0.017 / 0.012 | **0.450 / 0.350** | 0.223 / 0.160 | **0.911 / 0.974** | Clean short stops & NFE, yet low open diversity & `35%–45%` `<12w` |
| **`Explicit LTR` (`T=L/2` Parallel)** | 0.150 / 0.106 | **0.059 / 0.107** | 0.206 / 0.169 | 0.192 / 0.154 | — | High repetition (`5.9%–10.7%`), `EarlyCut 0.163/0.125`, `PPL 35.24/18.23` |

- **Screening Findings (`fm4_30`, `20` prompts):** Prompt perturbation alone (*TAPS without EOS control*) collapses `Dream` on confidence-ordered decoding (`SymClean% 0.700 -> 0.300`, `64/80` empty CovQA draws at pos 0); running `EOSER + ASS` cuts Mean NFE to **`6.5`** yet spikes `mean_rep4` to **`0.207` (Dream) / `0.108` (LLaDA)**. Note also that stand-alone `EOSER` was screened on `fm4_30` (`Short<12w 0.225–0.312`, LLaDA `T=L/2 Rep4=0.088`) and is queued as `Step B0` on `val_unseen` + `short_suite` to cleanly separate `EOSER` from `TAPS`.

### Finding 4 — Commitment-Order Exploration Separately Unlocks Diversity & Negative Controls

- **Order Stochasticity Independent of Length (`WS-1`, `fm4_30`):** When termination is held equal (`eos35` active), enabling stochastic unmasking order (`alg_temp=1.0`) lifts `MaskGIT+ SymValidPair` on both models (`0.036 -> 0.119`, `p_Holm=0.0120` Dream; `0.039 -> 0.114`, `p_Holm=0.0072` LLaDA) and early prefix diversity (`Prefix W=32`: `2.781 -> 4.557` Dream; `2.725 -> 4.223` LLaDA, `p_Holm=0.0072`).
- **Explicit Negative & Forensic Controls *(Appendix Material)*:** Compressing steps on `PopQA Full (200q)` (`T=64->16`) produces **no tail knowledge collapse** (`R-THR = 0.990 [0.837, 1.124]` Dream, `1.092 [0.930, 1.298]` LLaDA, `p > 0.74` — legacy `FM-3` claim dropped). Legacy "Dream AR-lock" stemmed from `fp16` `1e-10 -> 0` `NaN` bugs resolved in our `BF16+FP32` pipeline ([PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md)).

---

## 4. Conclusions & Exact Problem Formulation for the Proposal Half *(Bridge to Method §4)*

### 4.1. What Our Analysis Establishes
1. **Homogenization at fixed weights stems from two separable decoding bottlenecks:** *Bottleneck 1 (Termination / Usable Yield)* causes pos-0 empties and short stubs when left uncontrolled, yet causes repetition loops and `85%–99%` short-answer overshoot when suppressed blindly (`ON+ON`, `const05`) or globally (`Dream EOSER+TAPS`); *Bottleneck 2 (Commitment Order / Concentration)* traps valid draws inside a narrow subset of answer modes (`17` vs `43` groups on `LLaDA`) even after clean yield and short compliance are restored.
2. **Existing prompt-agnostic rules cannot solve both cleanly:** Soft step schedules still fail Dream short compliance (`0.604`) and loop (`6.2%–7.0%`), while raw prompt-embedding noise (`TAPS`) destabilizes conditioning and reduces `CovQA` breadth.
3. **Resolving reachable answer breadth requires pairing state-aware termination with non-corrupting order exploration at matched compute.**

### 4.2. The Exact Two-Mechanism Problem Chosen for Phase B
Under **fixed checkpoint weights**, **independent `i.i.d.` single-sample decoding**, and **matched compute (`T=L/2` primary, `T=L` robustness)**, our proposed Phase B intervention tests one focused hypothesis:

1. **Mechanism 1 — State-Dependent Stop Rule (Targets Yield & Right-to-Stop):** Decide whether to commit or defer a stop candidate using **left-prefix / canvas uncertainty already computed inside the current forward pass** — preventing premature pos-0/early stops on incomplete open or QA generations while allowing immediate natural termination once short-constraint answers stabilize (`>= 0.85` compliance). Crucially, to prove genuine state sensitivity beyond time schedules or length counters, it must beat **time-only `EOSER`** AND a **within-step shuffled-state control at identical denoising step $t$**.
2. **Mechanism 2 — Non-Corrupting Commitment-Order Exploration (Targets Answer-Group Breadth):** Apply calibrated position-order stochasticity (`TAPS` embedding noise disabled) to broaden reachable answer groups (`CovQA`) and conditional semantic spread (`InfChat`) across `K=8` draws without increasing `mean_rep4 >= 0.02`.

| Deliberately Excluded Out-of-Scope Design Choices | Reason for Exclusion |
| :--- | :--- |
| SFT / LoRA / RL weight retraining (*Rainbow/VoidPadding*, `ForkGRPO`) | Violates the fixed-weights decoding research question. |
| Cross-sample batch repulsion (`Self-Repulsive` `2609.39560`) | Violates independent `i.i.d.` deployment assumptions. |
| Prompt-type classifiers, dataset IDs, or short-prompt allowlists | Prevents genuine state-dependent generalization to unseen prompts. |
| Extra post-hoc remasking compute passes (`NFE > T`) in Phase B | Breaks iso-NFE comparison (`ReMDM-cap` is benchmarked in Phase C). |

---

## 5. Literature Positioning Across 22 Audited Papers *(Paper §6)*

*(Complete table with exact tested-split tags in [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md).)*

| Cluster | Representative Audited Works | Distinction & Remaining Novelty Boundary |
| :--- | :--- | :--- |
| **1. Homogenization & Knowledge Collapse (ACL'27 Theme)** | Sourati (`2508.01491`), Wright et al. (`2510.04226`, EMNLP'26), Rios-Sialer (`2601.06116`), `OLMo 3` (`2604.16027`) | Brings the `yield vs. within-valid concentration` audit to **decoding-time dLLM commitment rules** at fixed weights, anchored against AR references. |
| **2. `<eos>` Overflow & Length Control** | *Rainbow Padding* (`2510.03680`), *VoidPadding* (`2606.17999`), *EOSER* (`2509.23924`), *DAEDAL* (ICLR'26) | Adds native `BF16` matched-state bidirectional `<eos>` causal forks + `n=60` continuation rollouts (`15/15` on both models), and benchmarks *EOSER*/*DAEDAL* on unseen `K=8` answer breadth & short compliance. |
| **3. Exploration & Conditioning** | *TAPS* (NeurIPS'26, `2601.22629`), *SAKE* (`2608.00024`), *Self-Repulsive* (`2609.39560`), *IMH* (`2604.00375`) | Demonstrates empirically that `TAPS` behavior depends strongly on base sampler, checkpoint, and validity criteria (`Dream C01 64/80` empty vs `LLaDA`); maintains strict `i.i.d.` single-sample decoding. |
| **4. Order Bias & Parallel Decoding** | *FFS* (`2610.24795`), *TPP/EGI* (`2609.34509`), *Fork-dLLM* (`2609.39859`), *RPD* (`2609.36452`) | Credits *FFS* for establishing sampler-induced homogenization on Dream/LLaDA; identifies **`RPD`** (layer stability + cumulative prefix entropy) as the closest mechanistic comparator if Phase B uses prefix uncertainty to defer commits. |
| **5. Post-Hoc Remasking** | *ReMDM* (`2503.00307`), *Re-eval Confidence Remasking* (NeurIPS'26, `2606.12232`, `WINO`) | Separates initial commitment timing/order from post-hoc token revision (`ReMDM-cap` included as Phase C comparator). |

---

## 6. Bounded Phase B Pilot, Locked Gate B (`V3.2`) & Phase C Mandate

**Paper Archetype (`Option A`):** The analysis half (`Sections 1–3`) stands as a complete **mechanism-driven diagnosis of decoding-time homogenization**. Phase B runs as a lean, falsifiable intervention test (`Step B0 -> B1 -> B2`); we escalate to *"Diagnosis + Minimal Principled Fix"* **only** if both factors show independent causal value, pass all locked Gate B rules below, and confirm true idea-breadth gains in Phase C human auditing:

1. **Step B0 — Fill Stand-Alone `EOSER` & Parameter-Matched `Base` Validation Anchors:** Run stand-alone time-scheduled `EOSER` (`TAPS = off`) on `val_unseen` (`40q`) + `short_suite` (`24q`), AND evaluate all four parameter-matched `Base` checkpoints (`Dream-7B-Base`, `LLaDA-8B-Base`, `Qwen2.5-7B-Base`, `Llama-3.1-8B-Base`) on `val_unseen` (`40q`) to lock the exact pre-training vs. decoding gap before Phase B controller design.
2. **Step B1–B2 — Minimal `2×2` Mechanism Pilot (`TAPS = off`, `T = L/2` Primary, Both Checkpoints):**
   - Cross `{Time-only EOSER vs. Unified State-Dependent Stop Rule}` × `{Deterministic Confidence Order vs. Calibrated Order Exploration}`, plus **within-step shuffled-state controls** at fixed $t$, `CovQA` matched-hit distinct-group analysis, `RPD` baseline comparison if prefix uncertainty drives gating, and `T=L` robustness confirmation.

### Pre-Committed Gate B (`V3.2` — Applicable Phase B → Phase C)
- **Primary Outcome (`InfChat` `SymValidPair`):** One-sided 95% lower prompt-bootstrap CI bound of `(candidate - stand-alone EOSER)` **strictly `> 0`** at `T=L/2` (`T=L` and both models reported individually; AR shown descriptively).
- **`CoverageQA` Non-Inferiority vs. Matched AR (Same Prompt & Split):** Let $\Delta = \mathrm{NR@8}_{\text{candidate}} - \mathrm{NR@8}_{\text{AR}}$ with exact $\min(8, G_q)$ denominators. Pass iff one-sided 95% lower CI bound of $\Delta$ exceeds **`-0.025`** ($\delta_{\rm cov} = 0.025$), reported alongside distinct answer-group counts at matched valid hits.
- **Non-Skippable Quality Constraints (`95%` CI wholly on passing side; crossing CI = *inconclusive*):** `mean_rep4 < 0.02`, `SpuriousRefusal <= 0.05`, `SymClean% >= 0.85`, and `Short Compliance >= 0.85` *(any held-out short compliance claim must be verified on a newly pre-locked short slice)*. **Diagnostics only:** `EarlyPunctCut`, `Distinct-2`, `Prompt-Macro GeoPPL`, `BGE Align`, Mean NFE.
- **Phase C Guarantee (Proceeds Regardless of Controller Outcome):** Consolidated `BF16` run on untouched **`test_unseen` (`95 CovQA + 50 InfChat`, reported separately from aggregate `445q`)** plus **Blind Dual-Annotator Set-Level Human Audit** (`Krippendorff's alpha`, per-response relevance/completeness/factuality, and distinct valid ideas per `K=8` set).

---

## Appendix A — Reproducibility & Repository Traceability Map

| Publication Label in Main Text | Internal Code / Run ID / Source File |
| :--- | :--- |
| `Default Confidence Decoding` (`T=L / T=L/2`) | `C00` (`maskgit_plus` / `low_confidence`, `ws5_*_c00_*`, `results/phase_a5_ws5/`) |
| `Prompt-Perturbed Decoding (TAPS)` | `C01` (`taps_sigma=0.20, psi=0.90, window=[0.1,0.7]`, `src/ws5_samplers.py`, `ws5_*_c01_*`) |
| `Time-Scheduled Stop Scaling (EOSER)` / `+ASS` | `C10` (`eoser_min_gamma=0.4`, `ws5_*_c10_*`) & `ws5_*_eoser_ass` (`mean_nfe=6.5`) |
| `Combined EOSER + TAPS` | `C11` (`ws5_val_{dream,llada}_c11_{thalf,tfull}`, `ws5_short_{dream,llada}_c11_thalf`) |
| `Hard Block ON+ON` / `Hard Block const05` | `ws5_val_*_on_on_thalf` (`entropy, eos35, alg_temp=1.0`), `ws5_val_*_const05_tfull` (`alg_temp=0.5`) |
| Bidirectional `<eos>` Fork & Rollouts | `WS-3 BF16` (`scripts/run_ws3_eos_intervention.py`, `results/phase_a5_ws5/ws5_ws3_bf16/`) |
| Full Stage 1/2 Statistical Tables & Figure Generator | `scripts/analyze_ws5_results.py`, `scripts/generate_v32_figures.py`, `results/phase_a5_ws5/ws5_complete_report.json` |
