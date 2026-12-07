# Which Answers Remain Reachable? Decoding-Time Homogenization in Diffusion Language Models (`V3.3 — FINAL Paper-Ready Phase A`)

> **Target Venue:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Document Role:** **FINAL CLOSED Phase A Blueprint (`Sections 1–3` Complete & Verified across `WS-5 + E1–E8 + E6 V2`)** + **Locked Phase B Method Specification (`Sections 4–6`)**.
> **Status (`2026-12-03`):** **All 7 Phase A Closure Gates (`P1–P7`) PASSED.** `0` leaked items from `test_unseen` (`145q`); `28/28` unit tests passing; **`172.18 CU`** Colab balance 100% preserved for Phase B & Phase C (`$0.00` Modal billed).
> **Companion Records:** [PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md) | [PHASE_B_ORDER_CONTROL_RUNBOOK.md](PHASE_B_ORDER_CONTROL_RUNBOOK.md) | [PAPER_EXPERIMENT_SCOPE.md](PAPER_EXPERIMENT_SCOPE.md) | [PHASE_A_FINAL_REPORT.md](PHASE_A_FINAL_REPORT.md) | [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md) | [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)

---

## Abstract *(Written LAST — Every Clause Traced 1-to-1 to Locked Claims `C0–C5`)*

When an instruction-tuned language model is queried repeatedly, how many distinct, valid answers remain reachable? While output homogenization in autoregressive (AR) models is largely studied as a consequence of post-training weight updates, discrete diffusion language models (dLLMs) also lose reachable breadth *at decoding time under fixed weights* through two separable decisions: **when to commit stop tokens (`<eos>`)** and **in what order to unmask tokens**. Evaluating two instruction-tuned dLLMs (`Dream-7B-Inst`, `LLaDA-8B-Inst`), their four parameter-matched `Base` checkpoints, and AR references (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`) in `Native BF16` under a symmetric, cross-embedder-verified protocol (`Spearman rho = 0.919–0.981` across `BGE-M3`, `Contriever`, and `E5-large-v2`; `0.53%` cross-family matcher sensitivity), we show that fixed-canvas 2025–2026 inference remedies expose two distinct bottlenecks (while variable-length `DAEDAL` recovers `CovQA` on `Dream` yet still underperforms on open-ended diversity). First, **prompt-embedding perturbation (`TAPS`)** collapses usable yield on `Dream-7B-Inst`: the instant `TAPS` activates (`step 4/7`), position-0 stop probability spikes `>110×` (`0.005 → 0.574` even at `sigma = 0.05`), producing `74–96/160` empty outputs alone (`41–50/160` with `EOSER`); forbidding position-0 stop tokens eliminates empty collapse (`74 → 0`, recovering `7 → 22` answer groups, `p_holm = 0.032`). Second, **time-scheduled stop scaling (`EOSER`)** removes empty outputs (`0/160`) and preserves short-answer compliance (`0.875–0.917`), yet traps `LLaDA-8B-Inst` inside a hard reachability ceiling: across `K=8 → 32` draws and `4` exchangeable seeds, `LLaDA` with `EOSER` (`± TAPS`) plateaus at `17–18` (`K=8`) and `22` (`K=32`) distinct answer groups — less than half of identical-weight `const05` (`28` at `K=8`, `45` at `K=32`; `p = 0.035` at matched hits) and a quarter of `Llama-3.1-8B-Inst` (`43` at `K=8`, `86` at `K=32`) — while still inducing `4`-gram repetition (`6.4%` on `Dream`, `p_holm = 0.034`). Matched-state bidirectional interventions (`30` prompts across open-ended and QA tasks; `40/40` early-`<eos>` incidence) confirm bidirectional `<eos>` spillover on open-ended prompts and `LLaDA CovQA` yet show suppressing `<eos>` alone fails to recover breadth or prevent overshoot. Phase B ([PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md)) therefore tests matched-temperature AR/dLLM controls (`T = 0.6` and `1.0`), pure non-stop order stochasticity across full-canvas and block-diffusion models (`SDAR-8B-Chat-b32`, `LLaDA2.0-mini`), and held-out confirmation (`test_unseen 145q` + blind dual-annotator human audit).

---

## 1. Introduction & Two-Bottleneck Story *(Paper §1)*

A core question of the ACL 2027 Special Theme (*Homogenization and Knowledge Collapse in LLMs*) is whether deployed models collapse the set of valid answers and ideas reachable across repeated independent queries. In autoregressive (AR) models, post-training alignment narrows broad pre-trained `Base` distributions (`50–56` distinct unseen `CoverageQA` answer groups down to `32–43` on `Qwen2.5-7B` and `Llama-3.1-8B`).

In discrete diffusion language models (dLLMs) such as **`Dream-7B`** and **`LLaDA-8B`**, text emerges iteratively from a `[MASK]` canvas with bidirectional attention. Consequently, **even at fixed weights** — and even before post-training (`Dream-Base` and `LLaDA-Base` reach only `17` and `21` groups under default deterministic decoding!) — **two distinct decoding choices govern which answers remain reachable**:

```mermaid
flowchart LR
    M["Fixed-Weight dLLM (Dream-7B-Inst, LLaDA-8B-Inst)"] --> B1["Bottleneck 1: When to Stop (Usable-Answer Yield)"]
    B1 -- "TAPS Prompt Noise (Dream)" --> F1["Pos-0 <eos> Collapse at Exact TAPS Onset (74-96/160 C01, 41-50/160 C11; Veto -> 0/160)"]
    B1 -- "Blind Hard <eos> Blocking (ON+ON / const05)" --> F2["Short-Answer Overshoot (0.005-0.141) & 4-Gram Loops (Rep4 4.4%-7.0%)"]
    B1 -- "Time-Only EOSER (C10: 0 Empty, Short >= 0.875)" --> B2["Bottleneck 2: What Order to Unmask (Within-Valid Concentration)"]
    B2 -- "Deterministic Confidence Ordering" --> F3["Hard Reachability Ceiling on LLaDA: K=8 17 grps -> K=32 22 grps vs 45 Same-Weight & 86 AR"]
    B2 -- "Phase B Target (Beat Stand-Alone C10 at Matched NFE)" --> G["State-Aware Stop + Non-Corrupting Order Exploration (Rep4 < 2%, Short >= 85%, Broad Groups)"]
```

### Explicit Claim Boundaries
1. **Fixed-Weights `i.i.d.` Scope:** Evaluates independent single-sample decoding (`K=8` primary, `K=32` scaling, `T=L/2` & `T=L`) without retraining or cross-sample batch repulsion.
2. **Three-Way Anchoring (No Pre-Training Confound):** Every dLLM sampler is anchored simultaneously against (a) alternative samplers on the **exact same `Instruct` weights**, (b) its own **parameter-matched `Base` checkpoint** on the exact same `20` unseen questions (`E4`), and (c) matched **AR `Base` & `Instruct` references**.
3. **Strict Split Governance ([SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)):** All Phase A evidence uses `val_unseen` (`20 CovQA + 20 InfChat`) and `short_suite` (`24q`). **`test_unseen` (`95 CovQA + 50 InfChat = 145q`) has `0` leaked items** and remains untouched for Phase C + external blind dual-annotator human evaluation.

---

## 2. Claim-to-Experiment Master Map (`C0–C5` → `WS-5 + E1–E8`)

Every sentence in the Abstract and Sections 3–4 traces directly to a pre-registered experiment and closure tag:

| Claim | Plain-Language Claim | Experiments Proving / Testing It | Pre-Registered Verdict | Scope Boundary / Honest Caveat |
| :---: | :--- | :--- | :---: | :--- |
| **C0** | Symmetric text-only evaluation + `CovQA` matching + `InfChat` diversity metrics are unbiased across AR and dLLMs. | Symmetric `src/metrics/` (`28` unit tests) + **`E6 V2`** (4-matcher invariance, `DeBERTa-v3-large` NLI, `Mistral-7B-Instruct` audit, `contriever` & `e5-large-v2`). | **`CONFIRMED`** | `Mistral-7B` judge scored `75%` (`9/12`) on the adversarial gate, so it is reported strictly as auxiliary; external blind human evaluation stays in Phase C. |
| **C1** | `TAPS` prompt perturbation causes immediate pos-0 `<eos>` empty collapse on `Dream` (NOT `EOSER`, NOT `LLaDA`). | **`E1`** (`2×2` on `val_unseen`/`short_suite`), **`E2`** (`sigma`/`gamma` sweeps), **`E3`** (exact onset step-`s*` margin + `--forbid-stop-at-pos0` veto), **`E8`** (4 seeds). | **`CONFIRMED & SHARPENED`** | Specifically caused by `TAPS` onset on `Dream` (`sigma=0.05..0.30` all fail); `EOSER` alone (`C10`) has `0/160` empty on both models. |
| **C2** | Committing one early `<eos>` spills over bidirectionally to neighboring masked positions. | `WS-3 BF16` (`15 InfChat`) + **`E7`** (`15 CovQA` + `40q` early-`<eos>` incidence scan) on both models. | **`CONFIRMED`** | Measures local spillover at early-`<eos>` states (which occur on `40/40 = 100%` of `val_unseen` `entropy` runs); distant suffix bins drop to `n=5–8` prompts. |
| **C3** | Suppressing `<eos>` alone trades short stops for loops, cutoffs, or overshoot without unlocking answer breadth. | `WS-3` + **`E7`** (`n=60` continuation rollouts), `WS-5` hard blocks (`ON+ON`/`const05`), **`E1`** (`C10` `short_suite` + `InfChat Rep4`). | **`CONFIRMED`** | Stand-alone `C10` (`EOSER`) saves `short_suite` (`0.875/0.917`), yet still violates `Rep4 < 0.02` on `Dream` (`0.0643`, `p_holm=0.034`) and `LLaDA` (`0.022–0.029`). |
| **C4** | Even with `0` empty outputs and high valid hits, deterministic ordering + `EOSER` traps `LLaDA` inside a hard reachability ceiling. | **`E1`** (`C10/C11` vs `C00`), **`E4`** (`4 Base` models), **`E5`** (`K=8→32` + equal-hit rarefaction), **`E6 V2`**, **`E8`** (`4` exchangeable chunks). | **`CONFIRMED & DIFFERENTIATED`** | `val_unseen` has `n=20` prompts/task (`test_unseen 145q` confirms power in Phase C). Differentiated cleanly: **Dream C11 = yield lag** (`K=32` converges to `30.0`), **LLaDA C11 = hard ceiling** (`K=32` plateaus at `22.0` vs `45.0` same-weight). |
| **C5** | Restoring breadth requires pairing state-aware stopping with non-corrupting order exploration (beating stand-alone `C10`). | Synthesis of `C1–C4` across all `30` `val_unseen` + `24` `CovQA`-only + `16` `short_suite` runs. | **`LOCKED FOR PHASE B`** | Evaluated in Phase B (`2×2` state-aware stop × order exploration, `TAPS=off`) and Phase C (`145q` + blind human audit). |

---

## 3. Verified Phase A Findings *(Paper §3 — Complete & Closed)*

### Claim `C0` — Measurement Fairness & Objective Cross-Validation (`E6 V2`)
To eliminate asymmetric trajectory bias (`Trap A`) and avoid subjective author grading during development, **`E6 V2`** audits all `30` `val_unseen` runs across four independent, deterministic tiers:
- **Tier 1 (`4`-Matcher Invariance & Alias-Free Counts):** Comparing `StrictExact_NFKD`, `Default_CovQA`, `Relaxed_Canonical`, and `Fuzzy_TokenF1_080` yields a maximum cross-family `|Strict − Default|` `NR@8` sensitivity gap of **`0.0053` (`0.53%`)** (`Dream 0.0017`, `LLaDA 0.0010`, `Llama 0.0063`, `Qwen 0.0063`). `LLaDA C11 (T=L)` scores **`17 / 17 / 17 / 17`** across all four matchers (`MultiGroupHit = 0.0%`, median `1.0` word/hit), vs **`28 / 28 / 28 / 28`** for same-weight `const05` and **`42 / 43 / 42 / 42`** for `Llama-AR` (`MultiGroupHit = 4.7%`, median `1.0` word/hit). Counting **without any ground-truth alias list** (`UniqueNormAnswers`) preserves the exact same `2.5×` collapse (`34` `LLaDA C11` vs `56` `const05` vs `86` `Llama-AR`).
- **Tier 2 (`DeBERTa-v3-large` NLI):** Bidirectional entailment finds **`0/76` (`T=L/2`) and `0/63` (`T=L`)** missed synonyms among `LLaDA C11` unmatched draws, and confirms the open-ended idea gap via `NLI-Distinct Idea Clusters` (`Llama-AR 5.80 [4.60, 6.90]` vs `LLaDA C00 3.20` and `LLaDA C11 4.50`).
- **Tier 4 (Cross-Embedder Invariance across `30` runs):** Recomputing `InfChat` `SymValidPair` with two unrelated embedding families confirms near-perfect rank agreement with `BAAI/bge-m3`: **`facebook/contriever` `Spearman rho = 0.9190`** (`p < 10^{-12}`) and **`intfloat/e5-large-v2` `Spearman rho = 0.9813`** (`p < 10^{-20}`).
- **Tier 3 (`Mistral-7B-Instruct-v0.3`, Auxiliary Disclosure):** Scored `9/12` (`75.0%`) on our pre-registered adversarial sanity gate (missing `adv_cov_fp_lead`, `adv_inf_topic_echo`, `adv_inf_preamble_stub`) and is therefore treated strictly as auxiliary rather than an oracle; on `200` stratified unmatched `CovQA` draws (`50/family`), it likewise found **`0/50`** missed valid `LLaDA` answers (`3/50` Dream, `5/50` Llama, `8/50` Qwen). Blind external dual-annotator human evaluation remains locked for Phase C (`test_unseen 145q`).

---

### Claim `C1` — `TAPS` Prompt Perturbation Triggers Pos-0 `<eos>` Yield Collapse on `Dream` (`E1 + E2 + E3`)

![Figure 1: Complete Base-to-Instruct Yield vs. Reachability](./figures/fig1_yield_vs_reachability_v33.png)

Completing the full `2×2` (`C00, C01, C10, C11`) on `val_unseen` (`E1`), sweeping `sigma`/`min_gamma` (`E2`), and probing exact `TAPS` onset (`E3`) isolates the empty-output failure cleanly (Figure 1, Figure 2):
1. **Clean Separation (`E1`):** Stand-alone **`EOSER` (`C10`)** produces **`0/160` empty outputs** on both `Dream` (`103–105` hits, `22` groups) and `LLaDA` (`81–97` hits, `17–18` groups), and restores `short_suite` compliance (`0.875` Dream, `0.917` LLaDA). Adding **`TAPS` (`C01` / `C11`)** collapses `Dream` into **`74–96/160` (`C01`)** and **`41–50/160` (`C11`)** empty pos-0 `<eos>` outputs (`C11 − C10`: `+0.256/+0.313`, `p_holm = 0.0320 / 0.0374`), while leaving `LLaDA` virtually empty-free (`0–2/160`).
2. **Exact Onset Smoking Gun (`E3`, Figure 2A):** Because `TAPS` activates at `progress >= 0.10` (`step 4` at `T=32`, `step 7` at `T=64`), probing the **exact pre-onset canvas state** proves that turning on `TAPS` even at **`sigma = 0.05`** (4× smaller than default!) spikes `P(stop@pos0)` by **`>110×–186×`** (`0.0052 → 0.5740` at `T=32`; `0.0038 → 0.7083` at `T=64`) and flips the position-0 logit margin by **`-10.1` to `-17.1` logit units** (`+6.98 → -3.11 / -4.62` at `T=32`; `+6.92 → -4.09 / -10.19` at `T=64`).
3. **Hyperparameter Invariance (`E2`) & Causal Veto Recovery (`E3`, Figure 2B):** Across all `sigma ∈ {0.05, 0.10, 0.20, 0.30}`, `Dream C01` stays stuck at `74/160` empty (`7` groups) and `C11` at `39–52/160` empty (`13–18` groups). Applying `--forbid-stop-at-pos0` cuts `Dream C01` empties **`74/160 → 0/160`** (`p_holm = 0.0320`, recovering groups **`7 → 22`, `+3.1×`**) and cuts `Dream C11` empties **`41/160 → 6/160`** (`p_holm = 0.0320`).

![Figure 2: Dream Exact TAPS-Onset Logit Flip, Sigma Invariance & Pos-0 Veto Recovery](./figures/fig2_taps_onset_and_veto_v33.png)

---

### Claim `C4` — Hard Reachability Ceiling on `LLaDA` vs. Yield Lag on `Dream` (`E1 + E4 + E5 + E8`)

![Figure 3: Reachability Scaling K=8->32, 4-Seed Stability & Equal-Hit Rarefaction](./figures/fig3_k_scaling_rarefaction_v33.png)

1. **`K=8 → 32` Scaling Separates Yield Lag from Hard Concentration (`E5`, Figure 3A):**
   - On **`Dream`**, `Dream C11` (`16.1` at `K=8`) **converges completely to `Dream C00` at `K=32` (`30.0 vs 30.0`)** — confirming `Dream C11`'s loss is **yield lag** from empty draws (and at prompt-matched `61` valid hits, `Dream C11 = 16.0 vs C00 = 15.0`, `p = 0.747`).
   - On **`LLaDA`**, `LLaDA C11` (`0/640` empty!) **hits a hard reachability plateau (`K=8: 17.5 → K=32: 22.0`)**, never even matching identical-weight `LLaDA const05`'s `K=8` score (`28.8`) and reaching **less than half of `const05` at `K=32` (`22.0 vs 45.0`)** and **one-quarter of `Llama-AR` (`86.0`)**.
2. **Equal-Hit Rarefaction & 4-Seed Stability (`E5 + E8`, Figure 3B):**
   - At **exact prompt-matched valid hits**, `LLaDA C11` spans **`17.0 vs 34.0`** groups vs `Llama-AR` (`p = 0.0100`, `71` matched hits) and **`17.0 vs 26.0`** vs same-weight `LLaDA const05` (`p = 0.0348`, `89` matched hits).
   - Across **4 exchangeable `K=8` seed blocks (`chunks 0..3`, `bsz=8`)**, distributions have **zero overlap**: `LLaDA C11 = [17, 20, 16, 15]` vs `LLaDA const05 = [28, 30, 27, 29]` vs `Llama-AR = [43, 49, 52, 43]`.
   - Across **all `E2` `min_gamma ∈ {0.2, 0.4, 0.6, 0.8}`**, `LLaDA C10` (`EOSER` alone!) stays trapped at **`16–17` groups** (and `LLaDA C11` across `sigma ∈ {0.05..0.30}` stays at **`16–19`**).
3. **Three-Way `Base` vs. `Instruct` Decomposition (`E4`, Figure 1):**
   - AR models start broad at `Base` (`Qwen-Base 50 → Inst 32`, `p_holm = 0.0374`; `Llama-Base 56 → Inst 43`).
   - dLLMs are already bottlenecked by deterministic confidence decoding at `Base` (`Dream-Base C00 = 17`, `LLaDA-Base C00 = 21` at `83` hits vs `Llama-Base 56` at `83` hits!). Yet switching the decoder on fixed `Instruct` weights unlocks **`34` groups on `Dream`** (`2×` `Dream-Base C00`) and **`28` groups (`K=32: 45`) on `LLaDA`** — proving massive latent breadth remains encoded in fixed weights but unreachable under deterministic `C00`/`EOSER` ordering.

---

### Claims `C2 & C3` — Universal Early-`<eos>` Incidence, Bidirectional Spillover & Why `<eos>` Blocking Alone Fails (`WS-3 + E7`)

![Figure 4: Bidirectional EOS Spillover & Complete Baseline Tradeoff Landscape](./figures/fig4_causal_eos_and_landscape_v33.png)

- **100% Population Incidence (`E7`):** Scanning all `40` `val_unseen` prompts (`20 InfChat + 20 CovQA`) under `entropy` decoding at `seed=42` shows **`40/40` (`100%`)** hit an early `<eos>` candidate state on both `Dream` (median step `2.0–2.5`) and `LLaDA` (median step `1.0–2.0`).
- **Bidirectional Spillover Across Tasks (`WS-3 + E7`, Figure 4A):** Committing one early `<eos>` raises neighboring `1–4`-token $P_{\text{EOS}}$ on both sides (`Dream InfChat +0.522 / +0.563`; `LLaDA InfChat +0.224 / +0.274`; `LLaDA CovQA +0.415 / +0.243`, all 95% CIs strictly `> 0`) and decays smoothly to near zero beyond `64` tokens.
- **Why Stop Suppression Alone Fails (`C3`, Figure 4B):**
  - Replacing `<eos>` with a lexical token (`Branch C`, `n=60` rollouts) removes `<12w` stubs on `InfChat` (`66.7%/55.0% → 0%`) yet induces prose cutoffs (`28.3%–50.0%`) and `10×` higher `Rep4` on `LLaDA` (`0.44% → 4.73%`); on `CovQA` (`E7`), it inflates `ActLen` (`6.3→27.9` LLaDA, `1.3→26.5` Dream) while leaving distinct groups flat (`16→18` LLaDA, `20→18` Dream).
  - Hard prompt-agnostic blocking (`ON+ON`, `const05`) unlocks `CovQA` groups (`33–34` Dream, `27–28` LLaDA) but destroys `short_suite` (`0.005–0.141`) and violates `Rep4 < 0.02` (`4.4%–7.0%`).
  - Even **stand-alone `EOSER` (`C10`)** — the cleanest existing baseline (`0/160` empty, `short_suite 0.875/0.917`) — **still fails `Rep4 < 0.02` on `Dream` (`0.0643`, `p_holm = 0.0336`) and `LLaDA` (`0.0217–0.0293`)**, leaves `Dream` at `22` `CovQA` groups (`SymValidPair 0.088–0.100`), and leaves `LLaDA` at `17–18` `CovQA` groups (`SymValidPair 0.069–0.096`, `p_holm < 0.004–0.037` vs `Llama-AR`).

---

## 4. Locked Phase B Handoff & Pre-Committed Gate B *(Ready to Execute)*

With Phase A closed and **`172.18 CU`** Colab balance preserved, Phase B proceeds directly from a sharper, cleaner anchor:
1. **Locked Phase B Control Baseline:** **Stand-alone `C10` (`EOSER`, `TAPS = off`)** at `T=L/2` primary (`T=L` robustness) — because `E1/E3` proved `TAPS` corrupts `Dream` without helping `LLaDA`, whereas `C10` is empty-free and passes `short_suite` (`>= 0.85`).
2. **Minimal `2×2` Mechanism Pilot (`TAPS = off`, `T = L/2`, Both Checkpoints):**
   - Cross `{Time-only EOSER (C10) vs. State-Dependent Stop Rule}` × `{Deterministic Confidence Order vs. Calibrated Order Exploration}`, plus **within-step shuffled-state control at fixed $t$** and **`RPD` baseline comparator** if prefix entropy gates stopping.
3. **Locked Gate B Criteria (Phase B → Phase C `test_unseen 145q` + Blind External Dual-Annotator Human Audit):**
   - `InfChat SymValidPair`: one-sided 95% lower prompt-bootstrap CI of `(candidate − C10)` **strictly `> 0`** at `T=L/2`.
   - `CovQA` Non-Inferiority vs. Matched AR: one-sided 95% lower CI of $\Delta\mathrm{NR@8} > -0.025$ (reported alongside distinct groups & equal-hit rarefaction).
   - Hard Quality Guardrails (`95%` CI wholly on passing side): `mean_rep4 < 0.02`, `SpuriousRefusal <= 0.05`, `SymClean% >= 0.85`, `Short Compliance >= 0.85` (verified on a newly pre-locked short slice for held-out claims).
