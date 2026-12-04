# Literature Survey & Calibrated Positioning Matrix (`2025 – Dec 2026`)

> **Audit Date:** `2026-12-02` *(Post-WS-5 & GPT-6.2-Astra V3.2 Review)*
> **Governing Scope:** [PROBLEM_SCOPE_V3.2.md](PROBLEM_SCOPE_V3.2.md) | [PHASE_A5_WS5_REPORT.md](PHASE_A5_WS5_REPORT.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)
> **Corpus:** **22 verified 2025–2026 papers** across 5 clusters, explicitly marking each comparator by whether it was **tested on `fm4_30` (`dev_touched`)**, **tested on `val_unseen` / `short_suite`**, **planned (`Phase C`)**, or **conceptual comparison only**.

---

## 1. Homogenization and Accessible Knowledge (ACL 2027 Special Theme)

| Paper | Venue / ID | Verified Scope & Findings | Positioning & Remaining Gap |
| :--- | :--- | :--- | :--- |
| **The Homogenizing Effect of LLMs on Human Expression and Thought** | Sourati et al., `arXiv:2508.01491` | Synthesizes interdisciplinary evidence on cross-output epistemic/linguistic homogenization in LLMs. | Motivates measuring cross-sample breadth rather than `pass@1` alone (conceptual framing). |
| **What and Whose Knowledge? Measuring Epistemic Diversity in Large Language Models** | Wright et al., EMNLP 2026 (`arXiv:2510.04226`) | Measures **factual claim diversity** across 27 LLMs (155 topics / 12 countries), finding lower epistemic diversity than web search. | Motivates `CoverageQA` multi-answer group breadth alongside open-ended sets (conceptual framing). |
| **The Homogenization Problem in LLMs: Towards Meaningful Diversity in AI Safety** | Rios-Sialer, `arXiv:2601.06116` | Frames mode concentration across repeated outputs as a pluralism/safety challenge. | Supports evaluating distribution breadth over `K=8` repeated draws (conceptual framing). |
| **Where Does Output Diversity Collapse in Post-Training?** | `arXiv:2604.16027` (04/2026) | Studies `OLMo 3` AR lineages; separates diversity loss from filtering invalid answers vs. residual concentration within valid answers. | **Exact methodological parallel & boundary:** we bring this yield (`H1`) vs. within-valid concentration (`H2`) question to **decoding-time commitment decisions at fixed dLLM weights**, benchmarked against `Qwen2.5-7B-Inst` and `Llama-3.1-8B-Inst` AR references (without claiming universal AR-vs-dLLM weight dichotomies). |

---

## 2. Termination, Padding, and Variable-Length Control

| Paper | Venue / ID | Core Mechanism / Finding | Status & Relationship to Our Evidence |
| :--- | :--- | :--- | :--- |
| **Rainbow Padding** (*Mitigating Early Termination in Instruction-Tuned dLLMs*) | `arXiv:2510.03680` (ICLR 2026) | Identifies dual role of `[EOS]`, `<eos>` overflow, and backward EOS propagation; mitigates via multi-token cyclic padding in SFT/LoRA training. | Credits Rainbow Padding for `<eos>` overflow & backward propagation; our **`WS-3 BF16`** adds matched-state bidirectional fork probes (`15/15` forked on both `Dream` and `LLaDA`, prefix `1–4` `+0.522 / +0.224`, suffix `1–4` `+0.563 / +0.274`) plus `n=60` continuation rollouts on `K=8` distributions (training-free at fixed weights). |
| **VoidPadding** (*Let `[VOID]` Handle Padding in MDLMs*) | `arXiv:2606.17999` (06/2026) | Separates `[VOID]` training padding from `[EOS]` termination during training. | Training-time intervention; conceptual comparison only (fixed weights assumed here). |
| **EOSER** (in *Taming MDLMs via Consistency Trajectory RL*) | `arXiv:2509.23924` (09/2025) | Introduces step-scheduled EOS confidence ranking (`c_i <- gamma_s * c_i`), Ascending Step-Size (`ASS`), and `CJ-GRPO`. | **Tested (`WS-5`, controlled port):** `gamma_s` scaling into shared `p_sample`/checkpoint `stop_ids` on `maskgit_plus` / `low_confidence` (`fm4_30`, `C10`); `EOSER+ASS` exploratory sanity run at `6.5` run-avg NFE (`Rep4 = 0.207` Dream, `0.108` LLaDA). Stand-alone `C10` on `val_unseen` + `short_suite` is queued as **Step B0**. |
| **DAEDAL** (*Beyond Fixed: Training-Free Variable-Length Denoising*) | ICLR 2026 (`Li-Jinsong/DAEDAL`) | Dynamic canvas expansion based on initial EOS confidence and mask insertion during decoding. | **Tested (`WS-2` `fm4_30`, `WS-5` `val_unseen` + `short_suite`):** on `fm4_30` `SymValidPair = 0.160 / 0.099`; on `val_unseen` `SymValidPair = 0.074 / 0.090` (`mean_rep4 = 0.017 / 0.012`), `Dream CovQA NormRecall = 0.223` (vs `Qwen-AR 0.210`), `short_suite = 0.911 / 0.974` (`Mean NFE` `49.8 / 43.6` on `val_unseen`), yet retains `35%–45%` `<12w` open-ended outputs and low `SymValidPair`. |
| **LR-DLLM** | `arXiv:2602.07546` (02/2026) | Regularizes length-induced confidence bias for variable-length generation. | Conceptual comparison (targets completion/infilling quality vs `K=8` valid diversity & answer-group breadth). |
| **Survival-Guided Length Control** | `arXiv:2608.26374` (EMNLP 2026) | Discrete-time survival selection of compute horizon from initial logits. | Conceptual comparison (optimizes horizon/speedup vs within-budget answer reachability). |

---

## 3. Exploration and Conditioning

| Paper | Venue / ID | Core Mechanism / Finding | Status & Relationship to Our Evidence |
| :--- | :--- | :--- | :--- |
| **TAPS** (*Denoising Time Matters: Diverse Generation in dLLMs*) | `arXiv:2601.22629` (**NeurIPS 2026**; ICML'26 SPIGM) | Formulates temporal division of labor and applies **time-annealed Gaussian perturbations + norm projection** to prompt conditioning embeddings; evaluates diversity and quality across multiple backbones. | **Tested (`WS-5`, adapted on shared `maskgit_plus` / `low_confidence` `C01`, `C11` + `Dream origin+TAPS` sanity on `fm4_30`):** shows perturbation effects **depend on base sampler, checkpoint, and validity metric**: Dream `origin+TAPS` achieves `CondDissim=0.517` only on `PairFrac=0.082` (`SymValidPair=0.042`, `SymVS m=4` supported on only `1` prompt); on `maskgit_plus`, Dream `C01` collapses (`SymClean% 0.700 -> 0.300`, `64/80` empty CovQA draws at pos 0), whereas LLaDA `C01` does not show that collapse (`0.062 / 0.082`). Prompt-embedding perturbation (`TAPS`) is kept conceptually distinct from decoding-order temperature noise (`WS-2d` `high_to_low`). |
| **Locally Confident, Globally Stuck** (`IMH`) | `arXiv:2604.00375` (**COLM 2026**) | Formalizes `Pass@1` vs `Pass@k` dilemma of greedy confidence selection; uses Independent Metropolis-Hastings (`IMH`). | Conceptual comparison (uses MH proposal/acceptance passes for reasoning `Pass@k`). |
| **SAKE** | `arXiv:2608.00024` (ICML 2026) | Guidance via order-2 Rényi entropy on token-embedding Gram matrices using accumulated semantic redundancy state. | Conceptual comparison (`SAKE` already maintains semantic redundancy state; Phase B restricts to within-sample prefix/termination state under matched NFE). |
| **Self-Repulsive Sampling (`SR`)** | `arXiv:2609.39560` (09/2026) | Penalizes tokens already chosen by parallel trajectories across a **coupled `K`-sample batch**. | Conceptual boundary: our experimental setup isolates **i.i.d. single-sample decoding** where repeated draws do not communicate across the batch. |

---

## 4. Commitment Order and Parallel Decoding

| Paper | Venue / ID | Core Mechanism / Finding | Status & Relationship to Our Evidence |
| :--- | :--- | :--- | :--- |
| **The Flexibility Trap** | `arXiv:2601.15165` (ICML 2026) | Shows arbitrary order narrows reasoning diversity by locking easy tokens first (`JustGRPO`). | Conceptual comparison (RL reasoning vs instruction decoding homogenization). |
| **Is Your Diffusion Sampler Actually Correct?** | `arXiv:2602.19619` (ICML 2026) | Shows few-step factorized samplers remain biased relative to HMM oracles until $T \to L$. | Complements our empirical `T=L` vs `T=L/2` comparisons (`fm4_30` & `val_unseen`). |
| **Low-Confidence Remasking Traps Flexibility (`TPP`, `EGI`)** | `arXiv:2609.34509` (09/2026) | Separates low-confidence filtering bias from `select-then-sample`; proposes `TPP` and `EGI`. | **Tested (`WS-2` on `fm4_30`):** under symmetric text criteria without EOS control, `TPP (OFF)` emits **`87.5% / 68.8%` outputs below 12 words** (`30%` refusals), `EGI (OFF)` reaches `SymValidPair = 0.261 / 0.155` yet emits **`47.5% / 27.5%` outputs below 12 words** (many unfulfilled preambles), and adding `eos35` shifts `mean_rep4` to `9.4%–20.6%`. |
| **Fork-dLLM** | `arXiv:2609.39859` (09/2026) | Hybrid AR-style fallback at high-entropy fork steps + `ForkGRPO`. | Control comparison note: **`Explicit LTR` (`WS-2`, `WS-5` `val_unseen`) tests deterministic left-to-right parallel decoding order** (`T=L` and `T=L/2`: `SymValidPair = 0.150 / 0.106` on `val_unseen` at `mean_rep4 = 0.059 / 0.107`), and **does not represent full hybrid `Fork-dLLM`**. |
| **Reliable Parallel Decoding (`RPD`)** | `arXiv:2609.36452` (09/2026) | Delays downstream commits using **cumulative prefix entropy and layerwise prediction stability**. | **Closest mechanistic comparator if Phase B uses prefix uncertainty to defer commits:** Phase B must either compare directly against an `RPD`-style baseline or keep its claim strictly focused on causal EOS-vs-order separation rather than claiming "prefix uncertainty gating" as a novel algorithm. Our **`WS-3 BF16`** (`15/15` forked both models; prefix `1–4` `+0.522/+0.224`, suffix `1–4` `+0.563/+0.274`) adds matched-state bidirectional `<eos>` causal attribution. |
| **Who Gets Unmasked? Sampler-Induced Bias (`FFS`)** | `arXiv:2610.24795` (10/2026) | Demonstrates that **commit rules narrow viewpoint/stereotype distributions on `Dream` and `LLaDA`**; proposes Fork-First Sampling (`FFS`). | **Credit explicitly for sampler-induced homogenization on `Dream` & `LLaDA`** (do not claim "first sampler-induced homogenization"). Our focus differs by disentangling `H1` usable yield from `H2` answer-group concentration (`CovQA` + `InfChat` + matched-state EOS interventions). |

---

## 5. Remasking and Compute

| Paper | Venue / ID | Core Mechanism / Finding | Status & Relationship to Our Evidence |
| :--- | :--- | :--- | :--- |
| **ReMDM** | `arXiv:2503.00307` (2025) | Sampler allowing revision of already-committed tokens across configurable compute budgets. | Planned **`Phase C` comparator (`ReMDM-cap`)** under matched compute accounting (distinct from initial commitment timing/order rules rather than dismissed via NFE). |
| **Re-evaluating Confidence Remasking in MDLMs** | `arXiv:2606.12232` (**NeurIPS 2026**; ICML'26W) | Audits WINO/Saber/COVER; finds confidence remasking yields minor gains under short blocks and **reduces diversity under stochastic decoding on WINO**. | Motivates separating initial forward commitment (`H1`/`H2`) from post-hoc remasking loops (conceptual framing). |

---

## 6. Tested Comparisons and Remaining Novelty Boundary

> Prior work establishes `<eos>` overflow and backward spillover, time-dependent exploration, and sampler-induced concentration. We test how commitment rules shape the number and variety of useful answers obtained across `K=8` independent i.i.d. draws from fixed instruction-tuned dLLM weights (`Dream-7B-Inst`, `LLaDA-8B-Inst`) compared with AR reference models (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`).
>
> In `WS-5`, crossing `EOSER` confidence ranking with `TAPS` prompt perturbations on a shared confidence-ordered sampler (`maskgit_plus` / `low_confidence`, `C00`) was screened in full `2×2` factorial on `dev_touched` (`fm4_30`) and evaluated for promoted `C11` and key controls (`C00`, `ON+ON`, `const05`, `DAEDAL`, `Explicit LTR`, `AR`) on `val_unseen` (`40q`) and `short_suite` (`24q`), complemented by **`WS-3 BF16`** (`entropy` causal probe, `15/15` forked on both checkpoints).

| Baseline / Comparator | Where Actually Evaluated | Remaining Open Question / Scope Boundary |
| :--- | :--- | :--- |
| `entropy (OFF)`, `Semi-AR B=32`, `AR (T=0.6/0.8/1.0)` | `pilot 30q`, `fm4_30`, `PopQA 200q` (`Phase A/A.5`) | `test_unseen` (`145q`) reserved for `Phase C`. |
| `TPP`, `EGI`, `Fixed (ON, ON)`, `const05`, `high_to_low` / `low_to_high` / `first_step` | `WS-1/2` (`fm4_30`); `(ON, ON)` & `const05` also on `val_unseen` + `short_suite` (`WS-5`) | Do not infer beyond tested splits without `test_unseen`. |
| `DAEDAL` (`ICLR'26`), `Explicit LTR` | `WS-2` (`fm4_30`) + `WS-5` (`val_unseen` + `short_suite`) | `Mean NFE` reported alongside; `Explicit LTR` is a sequential parallel order control, not hybrid `Fork-dLLM`. |
| `TAPS` (`C01`, `origin+TAPS`), `EOSER` (`C10`, `EOSER+ASS`), `C11 (EOSER+TAPS)` | `C00/C01/C10/C11/ASS/origin` screened on `fm4_30`; `C00/C11` on `val_unseen` + `short_suite` | Stand-alone `C10 (EOSER)` on `val_unseen` + `short_suite` is **Step B0** before Phase B controller ablations; `RPD` & `ReMDM-cap` remain explicit comparators for mechanism/Phase C claims. |
