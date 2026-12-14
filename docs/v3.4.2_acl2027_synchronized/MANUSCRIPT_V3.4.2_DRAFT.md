# Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models

> **Draft Status (`V3.4.3 — Stage I Pre-Method Closure`):** Working 8-page **ACL 2027 Main Conference** (*Special Theme Track: Homogenization and Knowledge Collapse in LLMs*) manuscript draft.
> - **Verified & Closed (`§1–§4`, Pre-Method Stage I):** All pre-method evidence across Phase A (`Card 1/2`, `Task 5A/5B`, `Gate M0-B`, `WS-2`, `WS-3/E7`), `Wave 0`, `Wave 1` (`Gate B1`), `Option A` (`n=100` calibration & `distinct_k_valid` audit), and **Stage I.2 Gap Closure** (`22` BF16 runs + `2` Matched-State Replay runs on Colab A100) traces verbatim to repository JSON outputs.
> - **Method & Confirmatory Split (`§5–§6`, `[OPEN FOR STAGE II R&D]`):** `§5` reports Phase B2 diagnostics (`PL(0.20)`, `PL(0.05)`, pruned `SAS-Commit`/`SN-COE`, $G_q$ heterogeneity) as empirical baselines, **keeping final Method design OPEN for Stage II** rather than locking `Strict TPP + PL(0.20)`. Sealed confirmatory splits remain completely untouched: `test_unseen (145q: 95 CovQA + 50 InfChat)` = **`0 / 145` touches**, `short_test_30` = **`0 / 30` touches**; **`161.17 CU`** Colab A100 balance reserved for Stage II Method R&D + `Phase C`.

> [!IMPORTANT]
> **TL;DR — Paper-at-a-Glance:**
> 1. **Phenomenon (`Discovery 1`):** Pre-trained Base dLLMs (`Dream-7B`, `LLaDA-8B`) already lose **51.8%–60.5%** of valid factual answer groups compared to matched-temperature AR twins (`17 vs. 43`, `p_holm = 0.0084` at `T=0.6`; `27 vs. 56`, `p_holm = 0.0091` at `T=1.0`, `2/4` Holm-significant), and `EOSER`-stabilized `Dream C10` stays frozen (`22 → 22`) when raising `T = 0.6 → 1.0`.
> 2. **Stopping Trade-Off (`Discovery 2`):** Stopping heuristics (`EOSER`) rescue open-ended yield at `T = 0.6` (`Short<12w: 65.0% → 30.6%` `Dream`, `68.1% → 21.2%` `LLaDA`), yet contract factual coverage (`30 → 23` on `LLaDA T=1.0`, `p_holm = 0.0676`), surge repetition (`Rep4 = 6.43%`), and degrade `Short32` accuracy (`Dream C10 = 0.792 < 0.85`). Controlled **No-Pos0 Bridges** show `<eos>` at `pos 0` drives `Dream` empties (`16/160` on `InfChat`), while banning `pos 0` merely converts 0-token empties into 1-token stubs because `<eos>` commits at `pos >= 1` (`earliest_eos = 1.00–1.30`).
> 3. **Unifying Mechanism (`Discovery 3`):** High latent Step-1 entropy persists in dLLM weights (`4.16–5.51` raw bits), yet standard decoders collapse diversity via **Confidence-Role Entanglement** in the commitment kernel $p_{\mathrm{commit}}(v\mid i,z_t) \propto p_{\mathrm{sample}}(v\mid i,z_t)\cdot a_t(i,v)$. **Matched-State Replay** at identical $z_t$ (`K=4, M=8`) proves `Strict TPP + PL(0.20)` lifts tail-token acceptance **31×–115×** (`KL` drops `1.41–2.30 → 0.26–0.57`) on both `Dream` and `LLaDA`, expanding factual coverage (`25 → 37` `Dream`, `22 → 29` `LLaDA`, `17 → 23` `LLaDA2.0-mini`) and valid-filtered open-ended diversity (`InfChat NB.102 valid: 1.40 → 3.20` / `3.40`, `Mistral valid: 1.55/1.60 → 2.40/2.55`). Clean `Strict TPP` factorials decompose `d_t = d_t^content + d_t^stop`, revealing `<eos>` tie-swapping (`StopShare = 0.941–0.994`) masked true `d_t^content` (`0.015–0.077`), while `Rank × Order` disappears once `LCR + EOSER` are removed (`p_perm = 0.9094` `LLaDA`, `0.1371` `Dream`).
> 4. **Open Method R&D (`§5`, Stage II Target):** Phase B2 prunes naive `SAS-Commit` (`Rep4 4.20–6.31%`, `ShortComp 0.688–0.708`) and `SN-COE`, while validation stress-testing (`C6`, `0/4` passing joint criteria at `n=20`) exposes a key **$G_q$ heterogeneity trade-off**: `PL(0.20)` expands wide prompts (`wide_gt15: +8` groups on `LLaDA`) but erodes narrow prompts (`covqa_112`, $G_q=3$, `2/8 → 0/8`), whereas `PL(0.05)` preserves narrow prompts (`0.000` loss, `22 → 27` groups). Designing adaptive, query-aware decoupled commitment is our Stage II target prior to sealed `Phase C`.

---

## Abstract

Preference alignment is widely treated as the primary driver of output homogenization in large language models (LLMs). We show that in discrete diffusion language models (dLLMs), substantial **decoding-induced restriction of valid-answer reachability** already emerges at the *base* pre-trained stage prior to instruction or preference tuning: under matched sampling temperatures (`T = 0.6` and `T = 1.0`), `Dream-v0-Base-7B` and `LLaDA-8B-Base` recover `51.8%–60.5%` fewer distinct factual answer groups than their matched autoregressive (AR) twins `Qwen2.5-7B` and `Llama-3.1-8B` on `CoverageQA val_unseen` (`K = 8`; e.g., `17` vs. `43` at `T = 0.6`, `p_holm = 0.0084`; `27` vs. `56` at `T = 1.0`, `p_holm = 0.0091`; `2/4` Holm-significant). Crucially, diagnostic probes establish that both base and instruct dLLM checkpoints retain high latent token entropy (`4.16–5.51` raw bits at position `0`), yet standard confidence-based decoders fail to translate predictive uncertainty into realized generation diversity.

We formalize this failure mode through **Confidence-Role Entanglement** in the decoder's commitment kernel, $p_{\mathrm{commit}}(v \mid i, z_t) \propto p_{\mathrm{sample}}(v \mid i, z_t) \cdot a_t(i, v)$, where a single confidence policy jointly couples sampled-token filtering (`LCR`), stopping-token (`<eos>`) competition, ranking temperature scale ($T_{\mathrm{rank}}$), and commitment order. Using clean, `x0`-independent causal disentanglement (`Gate B1` + Stage I.2 closure runs, `56` Native BF16 runs + `Matched-State Replay`), we establish three pre-method findings: (1) replacing sampled-confidence ranking (`LCR`) with token-independent max-probability ranking (`Strict TPP`) and stochastic order exploration (`PL 0.20`) raises tail-token acceptance $a_t(p \le 0.3)$ at identical canvas states $z_t$ by **`31×–115×`** (`0.0003 → 0.0207` on `Dream CovQA`, `0.0001 → 0.0115` on `LLaDA InfChat`; `KL` drops `0.95–2.30 → 0.26–0.57`), expanding `CoverageQA` groups (`25 → 37` on `Dream`, `p = 0.0315` vs. `LCR+PL(0.20)`; `22 → 29` on `LLaDA`; `17 → 23` on `LLaDA2.0-mini`) and valid-filtered `INFINITY-CHAT100` diversity (`DeBERTa-NB .102 valid: 1.40 → 3.20` `Dream`, `1.40 → 3.40` `LLaDA`; `Mistral valid: 1.55 → 2.40` `Dream`, `1.60 → 2.55` `LLaDA`); (2) stopping heuristics (`EOSER`) trade factual reachability and repetition (`Rep4 = 6.43%`, `Short32 Acc = 0.792` `< 0.85` on `Dream`) for open-ended fluency (`Short<12w: 65.0% → 30.6%` `Dream`, `68.1% → 21.2%` `LLaDA`; `GeoPPL: 39.76 → 12.58`), while controlled **No-Pos0 Bridges** show `<eos>` at `pos 0` triggers `16/160` empty `Dream InfChat` draws whose veto leaves valid idea diversity unchanged because `pos >= 1` `<eos>` still collapses prefixes (`earliest_eos = 1.00–1.30`); and (3) a clean `Strict TPP` temperature factorial (`pre-top-p`, no `EOSER`) + decomposed local displacement ($d_t = d_t^{\mathrm{content}} + d_t^{\mathrm{stop}}$) proves that previously observed `Rank × Order` interaction (`p = 0.0485`) arose from legacy `LCR+EOSER` coupling and disappears once decoupled (`p_perm = 0.9094` `LLaDA`, `0.1371` `Dream`), because `<eos>` slot ties (`StopShare = 0.941–0.994`) mask true content displacement (`0.015–0.077`). Finally, Phase B2 guardrails (`Short32`, `Rep4 < 2%`), per-task `DAEDAL` NFE accounting, and support-size ($G_q$) stress-tests prune naive `SAS-Commit` (`Rep4 = 4.20–6.31%`) and `SN-COE`, while showing fixed `PL(0.20)` loses accuracy on narrow prompts (`G_q = 3`: `2/8 → 0/8`)—motivating adaptive decoupled commitment in Stage II prior to sealed `Phase C`.

---

## 1. Introduction

Recent investigations of LLM homogenization highlight that strong fluency and single-sample accuracy can mask severe contraction in **valid-answer reachability**: whether repeated `i.i.d.` draws (`K = 8` or `32`) under fixed weights access distinct, valid factual answers and semantically diverse open-ended responses. Prior literature predominantly traces this contraction to post-training preference alignment—such as SFT, RLHF, and DPO typicality biases (Jiang et al., 2025; Qiu et al., 2026; Zhang et al., 2025)—while recent work explores pre-alignment origins (Fortier et al., 2026) and inference-time prompts to recover latent modes.

In discrete diffusion language models (dLLMs)—spanning full-canvas architectures (`Dream-7B`, Ye et al., 2025; `LLaDA-8B`, Nie et al., 2025) and block-diffusion models (`LLaDA2.0-mini`, `SDAR-8B`)—text generation proceeds via iterative masked prediction and selective position unmasking across a fixed canvas. Comparing dLLMs against matched autoregressive (AR) twins under **identical sampling temperatures (`T = 0.6`, `1.0`)**, we observe a striking departure from alignment-only accounts:

- **Pre-alignment contraction (`Discovery 1`):** `Dream-Base` and `LLaDA-Base` already recover **51.8%–60.5% fewer** factual answer groups than `Qwen2.5-Base` and `Llama-3.1-Base` (`17 vs. 43`, `p_holm = 0.0084` at `T=0.6`; `27 vs. 56`, `p_holm = 0.0091` at `T=1.0`, `2/4` Holm-significant). Furthermore, raising `T = 0.6 → 1.0` reliably opens AR models (`Qwen-Inst K=32: 26 → 49`; `Llama-Inst K=32: 47 → 86`) yet leaves `EOSER`-stabilized `Dream C10` frozen (`22 → 22`, `p = 1.0000`).
- **Stopping paradox & non-pos0 collapse (`Discovery 2`):** Stopping heuristics (`EOSER`, Yang et al., 2025) improve open-ended completion rate and fluency at `T=0.6` (`Short<12w: 65.0% → 30.6%` `Dream`, `68.1% → 21.2%` `LLaDA`; `GeoPPL: 39.76 → 12.58`, `43.83 → 10.10`), yet systematically depress factual `CoverageQA` groups (`LLaDA T=1.0: 30 → 23`, `p_raw = 0.0169`, `p_holm = 0.0676`), surge 4-gram repetition (`6.43%` on `Dream T=0.6`), and fail `Short32` accuracy (`Dream C10 = 0.792 < 0.85`). Dissecting `pos 0` vs. non-initial `<eos>` reveals an architectural split: `Dream C00` fires `16/160` `pos 0` empties on `InfChat` (`0/160` on `LLaDA`), yet a controlled **No-Pos0 Bridge** confirms that vetoing `pos 0` leaves clean yield, `SVP`, and valid idea clusters identical because premature `<eos>` commits at **slots `pos >= 1`** (`earliest_eos = 1.00–1.30`), collapsing prefixes into 1-token stubs (`'.'`, `'"'`).
- **Latent entropy vs. Confidence-Role Entanglement (`Discovery 3`):** Step-1 probes (`Gate M0-B`) prove dLLMs have *not* lost predictive uncertainty (`LLaDA-Inst` raw entropy at `pos 0`: `4.16` bits; `Dream-Inst`: `5.51` bits). Instead, confidence-based decoding couples four distinct decisions—token filtering (`LCR`), `<eos>` stopping competition (`Frac EOS Argmax = 0.850–0.941`), ranking temperature scale ($T_{\mathrm{rank}}$), and deterministic commitment order—inside a single acceptance kernel $a_t(i,v)$.

![Figure 1: Confidence-Role Entanglement & Empirical-Science Pipeline](./figures/fig1_framework_commitment_kernel_v342.png)

**Contributions.** Adopting an empirical-science workflow (Figure 1), our closed Pre-Method stage (`§1–§4`) contributes:
1. **Cross-Architecture & Pre-Alignment Evidence:** Controlled Base + Instruct comparisons across `10` checkpoints showing valid-answer reachability collapse (`51.8%–60.5%` Base deficit) exists prior to post-training and responds asymmetrically to temperature and sampling budget (`K = 8 → 32`).
2. **Mechanistic Formalization (`Commitment Kernel`) & Causal Disentanglement (`Gate B1` + Stage I.2 Replay):** We formalize **Confidence-Role Entanglement** via $p_{\mathrm{commit}}(v\mid i,z_t) \propto p_{\mathrm{sample}}(v\mid i,z_t)\cdot a_t(i,v)$, introduce `0`-NFE candidate acceptance ($\hat{a}(B)$) and decomposed local displacement ($d_t = d_t^{\mathrm{content}} + d_t^{\mathrm{stop}}$), run **Matched-State Mechanism Replay** proving `Strict TPP + PL(0.20)` elevates tail acceptance **`31×–115×`** at identical $z_t$, and separate clean `Strict TPP` temperature scaling from legacy `LCR+EOSER` artifacts (`Rank × Order p_perm = 0.9094` once decoupled).
3. **Diagnostic Pruning, $G_q$ Stress-Testing & Stage II Blueprint (`§5`):** Phase B2 (`24` BF16 runs) + standardized `Short32` (`L=64, steps=32`) and per-task `DAEDAL` NFE reporting prune `SAS-Commit` (`Rep4 4.20–6.31%`) and `SN-COE`, while validation $G_q$ heterogeneity dissection reveals why fixed `PL(0.20)` is *not* yet locked (`covqa_112`, $G_q=3$: `2/8 → 0/8` vs. `PL(0.05)`: `0.000` narrow loss).
4. **Calibrated Multi-Evaluator Open-Ended Stack (`Option A`, `n=100`, 5 seeds):** Full `NoveltyBench` calibration (`n=100`, `distinct_k_valid` after filtering empty/refusal outputs) and zero-leakage governance (`0 / 145 test_unseen`, `0 / 30 short_test_30`, `110 / 110` tests pass).

---

## 2. Related Work & Scope Boundaries

**LLM Homogenization & Knowledge Reachability.** Preference optimization narrows output distributions (*Verbalized Sampling*, Zhang et al., 2025; Jiang et al., 2025; Qiu et al., 2026), while Fortier et al. (EMNLP 2026) trace convergence back to base models and open-ended benchmarks (`NoveltyBench`, Zhang et al., COLM 2025; `CoverageQA`, Wong et al., NeurIPS 2024) quantify valid diversity. Rather than training data or RLHF alone, we isolate how *iterative non-autoregressive commitment rules* restrict reachable knowledge even in fixed-weight Base and Instruct dLLMs.

**Discrete Diffusion Decoding Policies.** Recent 2025–2026 work diagnoses individual facets of dLLM decoding—including arbitrary-order failure in reasoning, confidence filtering, two-temperature sampling, dynamic length/stopping schedules, and batch repulsion. Table 1 delineates our exact mechanistic scope relative to concurrent studies.

**Table 1: Scope & Mechanistic Differentiation Relative to Concurrent 2025–2026 Work**

| Concurrent Line | Primary Focus | Our Scope & Mechanistic Differentiation (`V3.4.3 Stage I`) |
| :--- | :--- | :--- |
| **`FFS`** (Che et al., `arXiv:2610.24795`) | Faithfulness gap between belief and sampled viewpoints (`Dream`/`LLaDA`) | Traces **multi-way coupling across `<eos>` stopping, sampled-token filtering (`LCR`), $T_{\mathrm{rank}}$ scale, and order** under matched NFE across factual reachability + open-ended diversity. |
| **`LCR Traps Flexibility` (`TPP/EGI`)** (Jeon et al., `arXiv:2609.34509`) | Attributes diversity loss to sampled-confidence `LCR` filtering | Shows unguarded `TPP` still truncates heavily in `WS-2` (`87.5%/68.8%`); isolates truly `x0`-independent **`Strict TPP`**, verifies `31×–115×` tail acceptance via Matched-State Replay, and shows $G_q$ heterogeneity under `PL(0.20)`. |
| **`A Tale of Two Temperatures`** (Olausson et al., `arXiv:2604.09921`) | Separates candidate sampling temperature vs. position-selection temperature | Runs full `pre-top-p` $T_{\mathrm{rank}} \times T_{\mathrm{sample}} \times \mathrm{Order}$ factorials under **clean `Strict TPP` (`no LCR, no EOSER`)** + decomposed $d_t^{\mathrm{content}} / d_t^{\mathrm{stop}}$, showing `Rank × Order` disappears (`p_perm = 0.9094`) once `LCR+EOSER` are removed while `<eos>` slot ties (`StopShare = 0.941–0.994`) dominate raw displacement. |
| **`Answer First, Reason Later`** (`arXiv:2608.05687`) & **`Flexibility Trap`** (`ICML 2026`) | Order locking degrades mathematical reasoning accuracy | Dissects multi-mode factual knowledge reachability, open-ended idea clusters, and `<eos>` stopping trade-offs rather than single-answer CoT reasoning. |
| **`EOSER`** (Yang et al., `2509.23924`), **`DAEDAL`** (Li et al., `ICLR 2026`), **`TAPS`** (Wu et al., `2601.22629`) | Stopping schedules, dynamic canvas expansion, prompt perturbation | Uncovers `EOSER`'s hidden factual/repetition cost & `Short32` failure (`0.792`); separates `Pos0` vs `pos >= 1` `<eos>` via No-Pos0 Bridges; provides controlled `TAPS` causal case study & per-task `DAEDAL` NFE accounting (`20.25/79.3` `Dream`, `5.45/81.7` `LLaDA`). |
| **`Self-Repulsive` (`SR`)** & **`ReMDM`** | Cross-sample batch repulsion / remasking | Strictly restricted to **training-free, fixed-weight, `i.i.d.` single-sample** decoding (`0` cross-draw coupling). |

---

## 3. Formalization & Experimental Protocol (`C0`)

### 3.1. Valid-Answer Reachability & the Commitment Kernel

Let $q$ denote a prompt and $z_t \in (\mathcal{V} \cup \{[\mathrm{MASK}]\})^L$ the canvas state at denoising step $t \in \{1, \dots, T\}$ with masked slot set $\mathcal{M}_t$. A standard fixed-NFE confidence-based dLLM decoder parameterized by token sampling temperature $T_{\mathrm{sample}}$, ranking temperature $T_{\mathrm{rank}}$, and commitment policy $q_{\mathcal{D}}$ updates $k_t = |S_t|$ positions per step:
$$\hat{\mathbf{y}}_t \sim \prod_{i \in \mathcal{M}_t} p_{\mathrm{sample}}(y_i \mid z_t; T_{\mathrm{sample}}), \qquad S_t \sim q_{\mathcal{D}}(S \mid z_t, \hat{\mathbf{y}}_t; T_{\mathrm{rank}}), \qquad z_{t+1} = \operatorname{Commit}(z_t, \hat{\mathbf{y}}_t, S_t)$$

Whenever $q_{\mathcal{D}}$ depends on candidate token identity $\hat{y}_i$—as in standard likelihood confidence ranking (`LCR`: $c_i = p_{T_{\mathrm{rank}}}(\hat{y}_i \mid z_t)$) or token-gated `EOSER` ($\gamma_t c_i$ when $\hat{y}_i = \mathrm{EOS}$)—Bayes' rule yields the realized committed token distribution:
$$p_{\mathrm{commit}}(v \mid i, z_t) \propto p_{\mathrm{sample}}(v \mid i, z_t)\, a_t(i, v), \qquad a_t(i, v) \triangleq P(i \in S_t \mid \hat{y}_i = v, z_t)$$
where $a_t(i, v)$ is the **commitment acceptance probability**. Rather than treating conditional probability alone as a novelty, this kernel formulates **three falsifiable empirical predictions** evaluated at **`0` extra NFE** via candidate-level histograms $\hat{a}(B) = \#\text{Committed in }B / \#\text{Sampled in }B$, **Matched-State Mechanism Replay** at identical canvas states $z_t$ (`K=4, M=8` resamples/step), and decomposed local commitment-set displacement $d_t = d_t^{\mathrm{content}} + d_t^{\mathrm{stop}}$ separating meaningful content-slot reordering from vacuous `<eos>` tie swaps:

- **M1 (Tail-Token Distortion):** Under `LCR`, valid tail candidates ($p \le 0.3$) suffer near-zero acceptance $a_t$; removing token-identity dependence (`Strict TPP`, $c_i = \max_{v} p_{T_{\mathrm{rank}}}(v \mid z_t)$) combined with stochastic position ordering restores tail acceptance (`31×–115×` at matched $z_t$), slashes $D_{\mathrm{KL}}(p_{\mathrm{commit}} \parallel p_{\mathrm{sample}})$, and expands valid-mode reachability.
- **M2 (`<eos>` Competition & Neighbor Spillover):** Early `<eos>` commitments absorb step budget (`StopShare = 0.941–0.994`) and increase neighbor $P_{\mathrm{EOS}}$, compressing short/open-ended prefixes even when content slots retain high entropy; banning only `pos 0` cannot fix open-ended truncation when `pos >= 1` `<eos>` remains active.
- **M3 (Scale-Coupled Displacement vs. Clean Temperature Separation):** Separating pre-top-$p$ $T_{\mathrm{rank}}$ from $T_{\mathrm{sample}}$ and removing `LCR+EOSER` reveals true content displacement $d_t^{\mathrm{content}}$ (`0.015–0.077`), isolating candidate entropy (`T_sample`) from ranking spread (`T_rank`).

### 3.2. Checkpoints, Splits, Metrics & Calibrated `Option A` Stack

- **Models (`10` Native BF16 checkpoints):** Two full-canvas dLLM + AR twin pairs (`Dream-v0-Instruct/Base-7B` vs. `Qwen2.5-7B-Instruct/Base`; `LLaDA-8B-Instruct/Base` vs. `Llama-3.1-8B-Instruct/Base`) and two fixed-block ($b=32$) block-diffusion models (`LLaDA2.0-mini` 16B MoE; `SDAR-8B-Chat-b32` 8B dense).
- **Zero-Leakage Datasets (`configs/split_manifest.json`):** (1) `CoverageQA` (`val_unseen = 20q`, sealed `test_unseen = 95q`; $L=64, T=32$, `unified_fewshot`); (2) `INFINITY-CHAT100` (`val_unseen = 20q`, sealed `test_unseen = 50q`; $L=128, T=64$, `chat_template`); (3) `Short-Answer Suite` (`val = 24q`, sealed `short_test_30 = 30q`; $L=64, T=32$, `chat_template`) enforcing a length/compliance guardrail against blind `<eos>` suppression.
- **4-Tier Evaluation & Statistical Protocol:**
  1. *Factual Reachability:* Prompt-level `Coverage Recall@K`, `Distinct Groups`, `Per-Draw Accuracy` (denominator $= K$), exact hypergeometric **Equal-Hit Rarefaction** (`math.comb`, reporting both $N_{\mathrm{common}}$ and $N_{\mathrm{informative}} = |\{q:\min(h_A, h_B) \ge 2\}|$), and paired bootstrap **Non-Inferiority** ($\delta_{\mathrm{NI}} = -0.03$). Exactness verified by `E6 V2` NLI audit (`0/805` missed `CovQA` synonyms in `Phase B2`; `max |Strict − Default| NR gap = 0.0073`).
  2. *Open-Ended Diversity & Fluency:* `BAAI/bge-m3` `SymValidPair` ($P(\text{both valid}) \cdot \mathbb{E}[1 - \cos(y_i,y_j)\mid \text{both valid}]$), `Rep-4%` ($<2.0\%$ guardrail), external `Mistral-7B-v0.3` `GeoPPL`, `DeBERTa-v3-large` NLI idea clusters, `distinct_k_valid` (filtering empty/refusal draws prior to clustering), and cross-embedder invariance (`e5-large-v2` $\rho=0.9813$, `contriever` $\rho=0.9190$).
  3. *Calibrated `Option A` Evaluator Stack (`0 CU`, external to Qwen & Llama):* Calibrated on full public `NoveltyBench` human partitions (`humans.jsonl`, $n=100, 8$ answers/prompt, gold $k=5.58$) and pairwise equivalence (`val.jsonl`, $n=100$, `5` shuffle seeds `[42..46]`). Switching `mistralai/Mistral-7B-Instruct-v0.3` (`NF4, T=0.0`) from single-shot 8-way JSON (`n=30`, `Humans ARI=0.237`, `Shuf-ARI=0.291`) to **`partition_pairwise`** (`n=100`) achieves **`12/12` adversarial pass**, eliminates cluster-count bias (`k=6.27 vs. 5.58`), reaches `Humans ARI = 0.450`, `CC = 0.430`, `distinct_k` $\rho = 0.410$, and permutation stability `Shuf-ARI = 0.828` (`Val Acc = 0.610, F1 = 0.702`), complementing `yimingzhang/deberta-v3-large-generation-similarity` (`thr=0.102`: `Adv 9/12`, `Val Acc = 0.800, F1 = 0.818, Humans ARI = 0.271, CC = 0.186, rho = 0.080, k = 3.02, Shuf-ARI = 0.751`; `thr=0.500`: `Adv 6/12`, `Val Acc = 0.760 (0.733), Humans ARI = 0.548, CC = 0.548, rho = 0.428, k = 7.61, Shuf-ARI = 0.993`) and bidirectional `DeBERTa-v3-large` NLI (`thr=0.60/0.70`: `Adv 9/12`, `Val Acc = 0.510/0.500`, `Humans ARI = 0.556/0.568`, `CC = 0.552/0.561`, `rho = 0.461/0.453`, `k = 7.05/7.10`, `Shuf-ARI = 0.949/0.974`).
  4. *Trajectory Diagnostics (`Wave 0` + Stage I.1):* Distinct **earliest `<eos>` step** ($\min_{i:y_i=\mathrm{EOS}}\tau(i)$) vs. **boundary `<eos>` step** ($\tau(\min\{i:y_i=\mathrm{EOS}\})$), per-draw `eos_before_pos0_rate`, length-stratified $H_{\mathrm{order}}$, early content diversity $D_t$, and decomposed local displacement $d_t = d_t^{\mathrm{content}} + d_t^{\mathrm{stop}}$ with `content_cond_displacement_dt` and `sel_stop_budget_share`. Significance uses paired `5,000`-bootstrap 95% CIs, `10,000`-permutation two-sided tests with `(b+1)/(B+1)` floor, and Holm–Bonferroni correction.

---

## 4. Mechanistic Analysis: Three Empirical Discoveries (`§4.1–§4.3`)

### 4.1. Discovery 1 — Restricted Reachability Beyond Preference Alignment (`Card 1`)

Under strictly matched decoding temperature (`T = 0.6` and `1.0`), pre-trained Base dLLMs exhibit a **51.8%–60.5% factual group deficit** relative to their pre-trained AR counterparts (`2/4` Holm-significant; Table 2, Figure 2A), confirming contraction originates prior to RLHF/DPO alignment.

**Table 2: Discovery 1 — Matched-Temperature Base & Instruct Comparison (`CoverageQA val_unseen`, `K=8` & `K=32`)**

| Model Pair (`val_unseen`) | `T` | `Base` Grps (`dLLM`/`AR`) | `ΔRecall@8 [95% CI]` | `p_raw` / `p_holm` | `Raref ΔGrps` (`N_comm`/`N_inf`) | `Inst C00 / C10` vs `AR` | `K=32` (`C10` vs `AR`) | `Base GeoPPL` (`dLLM`/`AR`) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream-Base` vs `Qwen-Base` | `0.6` | **17 / 43** | `-0.053 [-0.074, -0.032]` | `0.0006` / **`0.0084`** | `-0.65` (`14`/`12`) | `25 / 22` vs `22` | `29` vs `26` | `21.34` / `10.70` |
| `LLaDA-Base` vs `Llama-Base` | `0.6` | **21 / 44** | `-0.046 [-0.072, -0.020]` | `0.0044` / `0.0528` | `-0.43` (`12`/`11`) | `22 / 17` vs `32` | `22` vs `47` | `17.74` / `10.00` |
| `Dream-Base` vs `Qwen-Base` | `1.0` | **23 / 50** | `-0.051 [-0.101, +0.008]` | `0.0798` / `0.5585` | **`-0.87`** (`15`/`14`) | `31 / 22` vs `32` | `31` vs `49` | `23.01` / `12.49` |
| `LLaDA-Base` vs `Llama-Base` | `1.0` | **27 / 56** | `-0.058 [-0.087, -0.029]` | `0.0007` / **`0.0091`** | **`-0.79`** (`13`/`11`) | `30 / 23` vs `43` | `37` vs **`86`** | `21.66` / `10.74` |

Crucially, temperature responsiveness is asymmetric (Figure 2B): raising `T = 0.6 → 1.0` expands `Qwen-Inst AR` (`26 → 49` at `K=32`) and `Llama-Inst AR` (`47 → 86` at `K=32`; `ΔRecall = +0.020` at `K=8`), modestly opens unconstrained `C00` (`Dream: 25 → 31`, `LLaDA: 22 → 30`), yet leaves `EOSER`-stabilized `Dream C10` **completely frozen at `K=8`** (`22 → 22`, `ΔRecall = +0.0001`, `p = 1.0000`).

![Figure 2: Discovery 1 Base Reachability Gap & K-Scaling](./figures/fig2_discovery1_base_temp_gap_v342.png)

### 4.2. Discovery 2 — Stopping Trade-Off, Non-Pos0 Premature `<eos>`, & `TAPS` Case Study

**Table 3: Discovery 2 — Cross-Task `EOSER (C10)` Impact & `Wave 0` EOS Commit Timing (`val_unseen`)**

| Configuration (`T=0.6` unless noted) | `CovQA` Grps (`C00`→`C10`) | `InfChat Short<12w` | `InfChat GeoPPL` | `InfChat Rep4%` | `Earliest EOS` | `Boundary EOS` | `Pos0 Step` | `EOS<Pos0 Rate` | `ActLen` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream-Base C00` | `17` | `31.9%` | `21.34` | `2.21%` | `18.00` | `18.00` | `15.72` | **`0.000`** | `63.83` |
| `Dream-Inst C00 → C10` | `25 → 22` | **`65.0% → 30.6%`** | **`39.76 → 12.58`** | `0.67% →` **`6.43%`** | `1.30 → 17.06` | `7.22 → 19.60` | `15.41 → 10.73` | **`0.750 → 0.263`** | `15.04 → 55.93` |
| `LLaDA-Base C00` | `21` | `35.6%` | `17.74` | `4.20%` | `14.00` (`n=1`) | `14.00` (`n=1`) | `13.64` | **`0.006`** | `63.56` |
| `LLaDA-Inst C00 → C10` | `22 → 17` | **`68.1% → 21.2%`** | **`43.83 → 10.10`** | `0.07% → 2.17%` | `1.10 → 17.31` | `16.11 → 20.80` | `21.48 → 10.03` | **`0.900 → 0.369`** | `2.02 → 40.07` |
| `LLaDA-Inst C00 → C10 (T=1.0)` | `30 → 23` (`p=.0169`) | `54.4% → 41.3%` | `47.19 → 21.22` | `0.65% → 1.57%` | `1.00 → 3.14` | `16.96 → 21.81` | `29.14 → 15.22` | `0.950 → 0.688` | `1.51 → 14.25` |

*Notes:* On `CovQA Base`, only `n=1` prompt per model emitted an `<eos>` token (so Base EOS timing is purely anecdotal). At `T=1.0`, `Dream-Inst C00 → C10` likewise shifts `InfChat Short<12w: 52.5% → 41.3%` (`matched_temp_report.json`).

Three mechanistic findings unify stopping behavior (Table 3, Figure 3):
1. **Unintended Cross-Task Cost of `EOSER`:** Suppressing `<eos>` rescues `INFINITY-CHAT100` completion length and fluency (`Short<12w: 65.0% → 30.6%` `Dream`, `68.1% → 21.2%` `LLaDA`; `GeoPPL: 39.76 → 12.58` and `43.83 → 10.10`), but reduces `CoverageQA` groups across *all* four `(model, T)` contrasts (`LLaDA T=1.0`: `30 → 23`, `p_raw = 0.0169`, `p_holm = 0.0676`, rarefaction `-0.24`), pulls `Pos0 Step` earlier (`15.41 → 10.73` `Dream`, `21.48 → 10.03` `LLaDA`), elevates `Rep4%` (`6.43%` `Dream T=0.6`), and breaks standardized `Short32` compliance (`Dream C10 = 0.792 < 0.85`).
2. **Pos0 Veto vs. Non-Pos0 Premature `<eos>` (`WS-3/E7` + InfChat No-Pos0 Bridge):** Base models rarely emit `<eos>` before `pos 0` on `CovQA` (`n=1` prompt; `0/160` on Instruct `CovQA`). On `InfChat`, however, `Dream` vs. `LLaDA` diverge sharply: `Dream C00` emits **`16/160` `pos 0` `<eos>`** empties (`infchat_002`: `['']*8`), whereas `LLaDA` has **`0/160` `pos 0` `<eos>`** across all configurations. Running a 4-run **InfChat No-Pos0 Bridge** (`forbid_stop_at_pos0=False` vs. `True`) isolates the exact role of position `0`: vetoing `pos 0` drops `Dream` empty rate (`10.0% → 0.0%` under `Strict+Det`; `7.5% → 0.6%` under `Strict+PL20`), yet **`Clean%` (`0.831`, `0.794`), `SVP` (`0.107`, `0.130`), and all `Option A` `valid`-filtered cluster counts remain completely identical**, because premature `<eos>` still commits at **`pos >= 1`** (`earliest_eos = 1.00–1.30`), reducing `0`-token empties to 1-token stubs. This is further corroborated by `WS-3/E7` local causal forks on affected prompts (`n=15` Prefix, `n=11` `Dream` Suffix, `n=8` `LLaDA` Suffix), where anchoring `<eos>` spikes adjacent $P_{\mathrm{EOS}}$ at the next step.
   - *Verbatim Case Study (`infchat_002`: "Create the first verse of a wedding vow.", `T=0.6`):* `Dream C00` emits `['']*8`; `Dream Strict+Det (Pos0 veto ON)` emits `['.', '.', 'I', '"', 'I', 'e', '.', '.']`; `LLaDA C00 Det` emits `['\u200b', '\u200b', '\u200b', '\u200b', 'I vow...', ...]`; whereas `LLaDA Strict TPP + PL(0.20)` produces 8 substantive verses (with `'Dearest love,'` as the sole 2-word fragment).
3. **Causal `<eos>` Case Study (`TAPS`):** Controlled prompt noise (`TAPS`) on `Dream` triggers a `>110×–186×` `P(stop@0)` spike at exact onset $s^\star$ (`74/160` empty draws at `T=0.6`), and `--forbid-stop-at-pos0` veto significantly eliminates empty failures (`74 → 0` empties, `p_holm = 0.032`), while factual Recall recovery alone does not survive Holm correction (`7 → 22` groups, `p_raw = 0.0274`, `p_holm = 0.1918`).

![Figure 3: Discovery 2 EOSER Cross-Task Trade-Off & Wave 0 Timing](./figures/fig3_discovery2_stopping_tradeoff_v342.png)

### 4.3. Discovery 3 — Causal Disentanglement of Confidence-Role Entanglement (`Gate B1`)

Step-1 entropy probes (`Gate M0-B`) confirm raw position-0 entropy remains high (`Dream-Inst: 5.51` bits, `LLaDA-Inst: 4.16` bits, `SDAR-8B: 3.31` bits) despite `<eos>` canvas dominance (`Frac EOS Argmax = 0.850–0.941`). **`Gate B1` (`34` Native BF16 runs) + Stage I.2 Gap Closure (`Matched-State Replay` & clean `Strict TPP` factorials)** causally isolate `LCR` filtering, `<eos>` slot ties, and temperature scale (Tables 4–5, Figure 4):

**Table 4: `Gate B1` Panel B1-A/B — Token-Position Decoupling (`K=8`) & Valid-Filtered `Option A` (`distinct_k_valid`)**

| Panel / Model | Policy (`0` x0-EOSER) | `Cov Grps` | `Cov Recall [95% CI]` | `Cov Acc` | `Local d_t` | `Run a_hat(<=0.3)` | `Inf Clean%` | `Inf SVP ↑` | `NB.102 / NLI.70 / Mistral Valid` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream` (`B1-A/B`) | `LCR` Det | `25` | `0.078 [0.040, 0.127]` | `0.588` | `0.000` | `0.003` | `0.806` | `0.082` | `1.40 / 3.95 / 1.55` (`C00` ref) |
| `Dream` (`B1-A/B`) | `LCR` + PL(0.20) | `31` | `0.086 [0.049, 0.129]` | `0.625` | `0.895` | `0.006` | `0.769` | `0.102` | — |
| `Dream` (`B1-A/B`) | `Strict TPP` Det | `27` | `0.083 [0.042, 0.132]` | `0.606` | `0.000` | `0.008` | **`0.831`** | `0.107` | — |
| **`Dream` (`B1-A/B`)** | **`Strict TPP` + PL(0.20)** | **`37`** | **`0.098 [0.060, 0.140]`** | **`0.625`** | `0.889` | **`0.015`** | `0.794` | **`0.130`** (`p=.0123`) | **`3.20 / 5.30 / 2.40`** (`CC 2.00`) |
| `LLaDA` (`B1-A/B`) | `LCR` Det | `22` | `0.081 [0.042, 0.129]` | `0.619` | `0.000` | `0.016` | `0.787` | `0.062` | `1.40 / 3.40 / 1.60` (`C00`, `Valid# 6.30`) |
| `LLaDA` (`B1-A/B`) | `LCR` + PL(0.20) | `22` | `0.082 [0.046, 0.126]` | `0.619` | `0.892` | `0.011` | `0.875` | `0.124` | — |
| `LLaDA` (`B1-A/B`) | `Strict TPP` Det | `23` | `0.084 [0.046, 0.131]` | **`0.631`** | `0.000` | `0.017` | `0.875` | `0.112` | — |
| **`LLaDA` (`B1-A/B`)** | **`Strict TPP` + PL(0.20)** | **`29`** | `0.080 [0.049, 0.117]` | `0.600` | `0.894` | `0.016` | **`0.900`** | **`0.162`** (`p=.0002`) | **`3.40 / 5.75 / 2.55`** (`CC 2.15`, `Valid# 7.20`) |
| `LLaDA2.0-mini` | `Strict TPP` Det → `+PL(0.20)` | **`17 → 23`** | `0.057 →` **`0.067`** | `0.781 → 0.769` | `0.000 → 0.825` | `0.011 →` **`0.031`** | — | — | — |

**Table 4b (Stage I.2): Matched-State Mechanism Replay (`identical z_t`, `K=4, M=8` resamples/step)**

| Model & Task | `lcr_det` `tail_a` (`KL`) | `eoser04_det` `tail_a` (`KL`) | `stpp_det` `tail_a` | **`stpp_pl20` `tail_a` (`KL`)** | Matched-State Tail Lift (`stpp_pl20 / lcr_det`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dream — CovQA` | `0.0003` (`1.4126`) | `0.0003` (`1.2296`) | `0.0037` | **`0.0207`** (`0.4405`) | **`69.0×`** |
| `Dream — InfChat` | `0.0003` (`2.1678`) | — | `0.0023` | **`0.0094`** (`0.5683`) | **`31.3×`** |
| `LLaDA — CovQA` | `0.0004` (`0.9545`) | — | `0.0017` | **`0.0177`** (`0.2635`) | **`44.3×`** |
| `LLaDA — InfChat` | `0.0001` (`2.2974`) | — | `0.0026` | **`0.0115`** (`0.5535`) | **`115.0×`** |

Matched-State Replay (Table 4b) resolves why cross-trajectory run-level histograms differed (`4.59×` on `Dream` vs. `0.98×` on `LLaDA` due to divergent visited states $z_t$): holding $z_t$ and logits strictly identical proves **`Strict TPP + PL(0.20)` amplifies tail-token acceptance `31×–115×`** across *every* model and task while slashing $D_{\mathrm{KL}}(p_{\mathrm{commit}} \parallel p_{\mathrm{sample}})$. On `Dream`, `Strict TPP + PL(0.20)` significantly outperforms `LCR + PL(0.20)` (`37 vs. 31`, `p = 0.0315`; rarefaction `35.51 vs. 30.88`, `p = 0.0498`), and `Option A` valid-filtered `InfChat` clustering doubles to triples idea diversity above both `C00` and AR twins (`Qwen-Inst AR`: `2.45 NB.102 / 1.55 Mistral`; `Llama-Inst AR`: `2.70 / 1.95`).

**Table 5: Legacy vs. Clean `Strict TPP` Temperature Factorial (`Pre-Top-P`, `LLaDA-Inst CovQA val_unseen`)**

| `T_rank` | `T_sample` | Legacy `Rank × Order` (`LCR+EOSER`, `Det → PL`, `K=8` / `K=32`) | Clean `Strict TPP` (`Det → PL` Grps, `K=8`) | `StopShare` (`LLaDA`) | `d_t^stop` (EOS Tie Swap) | **True `d_t^content`** |
| :-: | :-: | :---: | :---: | :---: | :---: | :---: |
| `0.6` | `0.6` | `19/.531 → 19/.506` (`d_t .560`, `K=32: 24→28`) | `24 → 29` | `0.941–0.994` | `0.815–0.879` | **`0.030`** |
| `0.6` | `1.0` | `20/.562 → 24/.519` (`d_t .446`, `K=32: 32→43`) | **`32 → 43`** | `0.941–0.994` | `0.815–0.879` | **`0.077`** |
| `1.0` | `0.6` | `18/.631 → 24/.613` (`d_t .288`, `p = 0.0485`) | Clean `Rank×Order` | `0.941–0.994` | `0.815–0.879` | **`0.015`** (`-50%`) |
| `1.0` | `1.0` | `23/.625 → 24/.581` (`d_t .247`) | `p_perm = 0.9094` | `0.941–0.994` | `0.815–0.879` | **`0.035`** (`-55%`) |

Crucially, Stage I.2 **clean `Strict TPP` factorials (`gamma=1.0, preserve_stop=False`)** reveal that the apparent `Rank × Order` interaction (`p = 0.0485`) under legacy `maskgit_plus + EOSER` disappears once `LCR` and `EOSER` are removed (`p_perm = 0.9094, p_holm = 0.9873` on `LLaDA`; `p_perm = 0.1371` on `Dream`). Furthermore, decomposing `d_t = d_t^content + d_t^stop` explains why raw `d_t` appeared near `0.89`: `<eos>` occupies **`94%–99%`** of slots (`StopShare = 0.941–0.994`), so meaningless `<eos>` tie-swaps (`d_t^stop = 0.815–0.879`) drown true `d_t^content` (`0.015–0.077`). Under clean separation, raising `T_rank = 0.6 → 1.0` halves true content displacement (`0.030 → 0.015`, `0.077 → 0.035`) while raising `T_sample = 0.6 → 1.0` expands `Strict TPP` groups (`24 → 32` `Det`, `29 → 43` `PL20`). Together, Tables 4–5 verify `M1` & `M3`.

![Figure 4: Discovery 3 Gate B1 Disentanglement & Uniform Pre-Top-P Factorial](./figures/fig4_discovery3_gate_b1_disentanglement_v342.png)

---

## 5. Preliminary Decoupling Diagnostics & Why Method R&D Remains Open (`Phase B2` → Stage II)

### 5.1. Candidate Decoupling Designs & Standardized `Short32` / Per-Task NFE Accounting

Guided directly by `Gate B1`, we evaluated candidate decoupling modules in a `2×2` factorial (`SAS-Commit × SN-COE`) on `Strict TPP`, plus leave-one-out `LCR`, `EGI`, and `PL(0.05)` (`24` Native BF16 runs on `val_unseen + short_suite`, `T = 0.6, K = 8`), supplemented in Stage I.2 by **standardized `Short32` (`L=64, steps=32`)** and **per-task `DAEDAL` NFE/wall-time separation**:
- **Position Selection (`Strict TPP`):** Token-independent ranking $c_i = \max_v p_{\theta}(v \mid z_t)$ before candidate sampling.
- **Candidate Stopping Control (`SAS-Commit`):** Budget-preserving contiguous-prefix `<eos>` gating for $t/T < 0.85$ enforcing $|S_t| = k_t$, $|\mathcal{M}_{t+1}| = |\mathcal{M}_t| - k_t$, and exact matched NFE, while logging `sas_fallback_activation_rate`.
- **Calibrated Order Exploration (`SN-COE` vs. Fixed `PL 0.20`):** Per-step z-scored log-confidence normalization with bisection tuning targeting `Local d_t = 0.35` (`SN-COE`), pitted directly against constant Plackett–Luce ordering (`--alg-temp 0.20`).

### 5.2. Factorial Results, Guardrails & 4-Architecture Transfer

**Table 6: `Phase B2` Complete Factorial, Guardrails & Zero-Tuning Cross-Architecture Transfer (`val_unseen`, `T=0.6`, `K=8`)**

| Model & Policy | `Cov Grps` | `Cov Recall` | `Cov Acc` | `Local d_t` | `SAS FB%` | `Inf Clean%` | `Inf SVP ↑` | `NLI Clust` | `Rep4%` (`<2%`) | `ShortComp` (`>=.85`) | `GeoPPL` | Gate B Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-7B-Inst (AR)` | `22` | `0.069` | `0.662` | — | — | `0.994` | `0.118` | — | `0.17%` | `1.000` | `9.02` | AR Twin |
| `Llama-3.1-8B-Inst (AR)` | `32` | `0.084` | `0.575` | — | — | `0.950` | `0.151` | — | `0.87%` | `0.859` | `5.93` | AR Twin |
| `Dream C00 Default` | `25` | `0.078` | `0.588` | — | — | `0.806` | `0.082` | — | `0.67%` | `0.948` (`Short32`) | `39.76` | Baseline |
| `Dream C10 (EOSER)` | `22` | `0.072` | `0.656` | — | — | `0.800` | `0.100` | — | *`6.43%` (Fail)* | *`0.792` (`Short32` Fail)* | `12.58` | Ref (Rep4/Short Fail) |
| `Dream DAEDAL` (`Cov 20.25 / Inf 79.3`) | `34` | `0.094` | **`0.669`** | — | — | `0.769` | `0.074` | — | `1.69%` | `0.870` (`NFE 20.42`) | — | Strong Comp |
| `Dream EGI` (`Step-1 Ent+TPP`) | `28` | `0.080` | `0.619` | `0.000` | — | **`0.931`** | **`0.190`** | **`5.55`** | `0.25%` | *`0.771` (`Short` Fail)* | `32.45` | Open-Ended Comp |
| `Dream Strict TPP Det` | `27` | `0.083` | `0.606` | `0.000` | — | `0.831` | `0.107` | `4.20` | `0.31%` | `0.948` (`Short32`) | `54.07` | Det Control |
| `Dream Strict TPP + SN-COE` | `30` | `0.085` | `0.594` | `0.831` | — | `0.750` | `0.118` | `4.75` | **`0.13%`** | `0.948` | `37.54` | *Pruned (Trails PL20)* |
| `Dream Strict TPP + SAS` | `24` | `0.076` | `0.619` | `0.317` | `13.3%` | `0.744` | `0.094` | `4.15` | *`5.04%` (Fail)* | — | — | *Pruned (Guardrail Fail)* |
| `Dream Full (SAS + SN-COE)` | `28` | `0.081` | `0.594` | `0.583` | `12.5%` | `0.738` | `0.109` | `4.00` | *`5.07%` (Fail)* | *`0.688` (Fail)* | `8.47` | *Pruned (Guardrail Fail)* |
| `Dream LOO LCR + Full` | `24` | `0.077` | `0.637` | `0.591` | `16.8%` | `0.750` | `0.112` | `5.05` | *`5.20%` (Fail)* | — | — | *Pruned (Guardrail Fail)* |
| **`Dream Strict + PL(0.20)`** | **`37`** | **`0.098`** | `0.625` | `0.889` | — | `0.794` | **`0.130`** | `4.50` | **`0.37%`** | **`0.922`** (`Short32`) | `39.20` | Val Baseline (Stage II open) |
| `LLaDA C00 Default` | `22` | `0.081` | `0.619` | — | — | `0.787` | `0.062` | — | `0.07%` | `0.984` (`Short32`) | `43.83` | Baseline |
| `LLaDA C10 (EOSER)` | `17` | `0.058` | `0.506` | — | — | `0.844` | `0.096` | — | *`2.17%` (Fail)* | `0.854` (`Short32`) | `10.10` | Ref (Rep4 Fail) |
| `LLaDA DAEDAL` (`Cov 5.45 / Inf 81.7`) | `24` | `0.073` | `0.637` | — | — | `0.787` | `0.090` | — | `1.22%` | `0.974` (`NFE 17.79`) | — | Strong Comp |
| `LLaDA EGI` (`Step-1 Ent+TPP`) | `28` | `0.077` | *`0.481`* | `0.000` | — | **`0.950`** | **`0.189`** | **`6.05`** | `0.65%` | `0.859` | `15.44` | Open-Ended Comp |
| `LLaDA Strict TPP Det` | `23` | `0.084` | `0.631` | `0.000` | — | `0.875` | `0.112` | `4.75` | **`0.13%`** | **`0.979`** (`Short32`) | `32.85` | Det Control |
| `LLaDA Strict TPP + SN-COE` | `26` | `0.076` | **`0.644`** | `0.788` | — | `0.856` | `0.141` | **`5.05`** | `0.25%` | `0.969` | `34.45` | *Pruned (Trails PL20)* |
| `LLaDA Strict TPP + SAS` | `27` | `0.074` | `0.581` | `0.362` | `10.4%` | `0.794` | `0.102` | `4.70` | *`4.20%` (Fail)* | — | — | *Pruned (Guardrail Fail)* |
| `LLaDA Full (SAS + SN-COE)` | `34` | `0.088` | *`0.500`* | `0.607` | `9.5%` | `0.731` | `0.101` | `4.35` | *`4.66%` (Fail)* | *`0.708` (Fail)* | `6.57` | *Pruned (Guardrail Fail)* |
| `LLaDA Strict + PL(0.05)` | `27` | **`0.092`** | **`0.625`** | `0.886` | — | — | — | — | — | — | — | **Zero Narrow Loss (`0.000`)** |
| **`LLaDA Strict + PL(0.20)`** | **`29`** | `0.080` | `0.600` | `0.894` | — | **`0.900`** | **`0.162`** | **`5.05`** | **`0.46%`** | **`0.969`** (`Short32`) | `24.09` | Val Baseline (Narrow -$G_q$ issue) |
| `LLaDA2.0-mini Det → +PL(0.20)` | **`17 → 23`** | `0.057 → 0.067` | `0.781 → 0.769` | `0.000 → 0.825` | — | — | — | — | — | — | — | **[Transfer +6]** |
| `SDAR-8B-Chat Det → +PL(0.20)` | **`23 → 26`** | `0.065 → 0.070` | `0.575 → 0.556` | `0.000 → 0.751` | — | `0.931 → 0.906` | `0.138 →` **`0.152`** | `5.65 → 5.55` | `0.79% → 0.65%` | — | `21.31 → 22.66` | **[Transfer +3]** |

*Per-Task `DAEDAL` Budgets (`Stage 1 + Stage 2` Mean NFE / Wall Time):* `Dream CovQA = 20.25` (`S1=5.0, S2=15.25`, `52.39s`) vs. `InfChat = 79.3` (`S1=6.0, S2=73.3`, `223.22s`); `LLaDA CovQA = 5.45` (`S1=1.0, S2=4.45`, `14.83s`) vs. `InfChat = 81.7` (`S1=5.6, S2=76.1`, `245.73s`).

**Qualitative Contrasts (`val_unseen` & `short_suite`):**
- *Factual Mode Expansion (`covqa_012`: "Name a chemical element that is a subclass of a nonmetal"):* `Dream C00 Det` repeats `['Hydrogen', 'Hydrogen', 'Hydrogen', 'Chlorine', 'Halogen', 'Halogen', 'Bor', 'Hydrogen']` (`Recall = 0.083`), whereas **`Dream Strict TPP + PL(0.20)`** recovers `['Oxygen', 'Hydrogen', 'Oxygen', 'Oxygen', 'Boron', 'Helium', 'Chlorine', 'Carbon']` (`5` valid elements, `Recall = 0.208`).
- *Short-Answer Guardrail (`short_title_02` / `short_num_03`):* Under `Full (SAS-Commit)`, verbose continuation causes `max_new_tokens=64` truncation on short items such as `short_title_02`, whereas `short_num_03` emits a full verbose paragraph rather than cutting mid-word and `Strict TPP + PL(0.20)` returns crisp concise answers.

![Figure 5: Phase B2 Guardrail Landscape, Cross-Architecture Transfer & Option A Calibration](./figures/fig5_wave2_phase_b2_gate_b_v342.png)

### 5.3. Stress-Testing `PL(0.20)`, Support-Size ($G_q$) Heterogeneity & Stage II R&D Targets

1. **`SAS-Commit` & `SN-COE` Remain Pruned:** Enforcing contiguous-prefix `<eos>` blocking (`SAS-Commit`) triggers `9.5%–16.8%` fallback rates, breaks `Rep4 < 2%` (`4.20%–6.31%`) and `ShortComp >= 85%` (`0.688–0.708`), and depresses `LLaDA CovQA Acc` (`0.631 → 0.500`). Meanwhile, raw z-scored `SN-COE` trails `PL(0.20)` on `Dream` (`30 vs. 37`) and `LLaDA` (`26 vs. 29`) because `<eos>` ties saturate raw `d_t`.
2. **Why `Strict TPP + Fixed PL(0.20)` Is *Not* Yet Locked (`C6` Validation Stress-Test & $G_q$ Heterogeneity):** Testing fixed `PL(0.20)` against primary joint confirmatory criteria on `val (n=20)` yields **`0 / 4`** passing comparisons (`dream_pl20_vs_c00`: `25 → 37, ΔRec = +0.01959, p = 0.0591, p_holm = 0.2364, NI = +0.037 [-0.044, +0.119]`; `dream_pl20_vs_daedal`: `34 → 37, ΔRec = +0.00404, p = 0.6233, p_holm = 1.0, NI = -0.044 [-0.100, +0.006]`; `llada_pl20_vs_c00`: `22 → 29, ΔRec = -0.00091, p = 0.9766, p_holm = 1.0, NI = -0.019 [-0.087, +0.050]`; `llada_pl20_vs_stpp_det`: `23 → 29, ΔRec = -0.00404, p = 0.9170, p_holm = 1.0, NI = -0.031 [-0.094, +0.031]`). Dissecting `CoverageQA` prompts by gold support size $G_q$ explains the failure: **`LLaDA PL(0.20)`** gains **`+8`** groups on wide prompts (`wide_gt15: ΔRec = +0.0225, rescued = 3`), **yet drops narrow prompts (`covqa_112`, $G_q=3$: `2/8 → 0/8`, `ΔRec = -0.3333`, `ΔAcc = -0.25`)**, dragging `narrow_le5 mean ΔRec = -0.1111`. Conversely, **`LLaDA PL(0.05)`** maintains **`narrow_le5 = 0.000`** (`Groups 22 → 27`, `Recall 0.0813 → 0.0920`, `Acc 0.619 → 0.625`, `rescued = 3, lost = 0`).
3. **Stage II Method R&D Targets (`161.17 CU` Available):** Before unsealing `Phase C`, Stage II will design a query-adaptive decoupled policy that (i) modulates stochastic position noise dynamically from content entropy/margin (preserving `narrow_le5` at `PL ≈ 0–0.05` while exploring `wide_gt15`) and (ii) controls non-pos0 `<eos>` premature termination on open-ended tasks without triggering `Short32` failure or `Rep4` bloat.

---

## 6. Confirmatory Protocol (`Phase C` — `[OPEN AFTER STAGE II METHOD R&D]`)

> **Sealed Execution Specification (`161.17 CU` Colab Balance, `0/145` `test_unseen` & `0/30` `short_test_30` Touched):** Sealed `Phase C` will execute *only after* Stage II validates an improved decoupled policy on `val_unseen`. Held-out `test_unseen (95 CovQA + 50 InfChat)` and `short_test_30 (30q)` remain strictly sealed across three pre-registered Holm–Bonferroni families (`C3–C5` Mechanism + `C6` Method), where primary method claim `C6` requires $\Delta\mathrm{Recall@8} > 0\ (p_{\mathrm{holm}} < 0.05)$ **AND** paired bootstrap $\mathrm{CI}_{\mathrm{lower}}(\Delta\mathrm{Acc}) \ge -0.03$ on `test_unseen CovQA (n=95)`.

**Table 7: Sealed Confirmatory Mechanism & Method Blueprint (`test_unseen 145q` + `short_test_30`, `[PENDING STAGE II + PHASE C]`)**

| Holm Family | Model / Policy Contrast (`test_unseen`, `K=8`) | `Cov Grps` | `ΔRecall@8 [CI]` (`p_holm`) | `NI ΔAcc [CI]` (`>= -0.03?`) | `Raref Δ` (`N_comm`/`N_inf`) | `Inf SVP ↑` | `Rep4%` (`<2%`) | `Short32 Comp` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1 (`C3`)** | `Base dLLM` vs `Base AR` (`Dream`/`Qwen`, `LLaDA`/`Llama`, `T=0.6 & 1.0`) | `[SEALED]` | `[SEALED]` | — | `[SEALED]` | `[SEALED]` | `[SEALED]` | — |
| **F1 (`C4`)** | `EOSER (C10)` vs `C00` (`Dream`, `LLaDA`) | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` |
| **F2 (`C5a`)** | `LCR` vs `Strict TPP` × `{Det, PL}` (`Dream`, `LLaDA`) | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` |
| **F2 (`C5b`)** | Clean `Strict TPP` `Sample × Order` (`Pre-Top-P`, `LLaDA-Inst`) | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | — | — | — |
| **F2 (`C5c`)** | Block Diffusion `Det → Stage II Policy` (`LLaDA2.0-mini`, `SDAR-8B-Chat`) | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | — |
| **F3 (`C6`)** | **`[Stage II Method]`** vs `C00` & Comparators (`DAEDAL`/`Strict TPP Det`) | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` |

**Table 8: Sealed `Option A` Multi-Evaluator Open-Ended Audit (`test_unseen InfChat 50q`, `[PENDING STAGE II + PHASE C]`)**

| Policy (`InfChat test 50q`) | `BGE SVP` | `E5 / Contr.` | `NB Valid` | `NLI Valid` | `Mistral Pairwise` | `GeoPPL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C00` / `Comparator` vs. **`[Stage II Method]`** | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` | `[SEALED]` |

---

## 7. Discussion, Limitations & Reproducibility

**Practical Guidance for dLLM Designers.** Our closed Stage I mechanistic findings clarify three design constraints: (1) sample temperature alone cannot overcome `LCR` confidence gating (`31×–115×` tail suppression at identical $z_t$) and `pos >= 1` `<eos>` premature termination; (2) broad prefix `<eos>` blocking (`SAS-Commit`) merely trades fluency for repetition (`4.20–6.31%`) and `Short` overshoot; and (3) uncalibrated stochastic ordering (`PL 0.20`) suffers from $G_q$ heterogeneity (`wide_gt15` gains offset by `narrow_le5` erosion), demanding query-adaptive exploration in Stage II.

**Limitations.**
1. *Pre-training Confounds Across Base Twins:* `Dream-Base` vs. `Qwen-Base` and `LLaDA-Base` vs. `Llama-Base` differ in pre-training objective, data mix, and tokenizer; therefore `C3` demonstrates a pre-alignment reachability gap (`51.8%–60.5%`), whereas same-weight interventions (`C5` + Matched-State Replay) establish causal decoder contribution.
2. *Validation Sample Size vs. Confirmatory Test:* Pre-method findings in `§4` and diagnostics in `§5` rest on `val_unseen (n=20)` prompts and `short_suite (n=24)`; Stage II validation and sealed `Phase C` confirmation (`n=95` / `50` / `30`) remain ahead (`§6`).
3. *Automated Open-Ended Audit Boundaries:* Because our `Option A` stack uses calibrated automated evaluators (`DeBERTa-NB`, `DeBERTa-NLI`, `Mistral-7B partition_pairwise`, `GeoPPL`, `3` embedders, `distinct_k_valid`) rather than human rating on our own `InfChat` outputs, `CoverageQA` serves as primary ground-truth evidence and `InfChat` as complementary multi-evaluator evidence.
4. *Inference Budget Accounting:* Fixed-NFE policies (`32` steps `CovQA`/`Short32`; `64` steps `InfChat`) are compared under exact equal NFE, whereas `DAEDAL` dynamically expands per-task NFE (`CovQA = 20.25` `Dream`, `5.45` `LLaDA`; `InfChat = 79.3` `Dream`, `81.7` `LLaDA`).

**Reproducibility & Governance (`experiment_ledger.json`).** All **`110 / 110`** unit tests (`pytest -q`, `37.28s`) pass cleanly after Stage I upgrades (`src/data_utils.py`, `src/daedal_sampler.py`, `src/matched_state_replay.py`, `src/llada_sampler.py`, `src/model_loader.py`, `src/block_order_sampler.py`, `src/metrics/stats.py`, `scripts/run_benchmark.py`, `scripts/analyze_stage1_premethod.py`). Zero `test_unseen (0/145)` or `short_test_30 (0/30)` items have been accessed (`clean_zero_leakage = True` across `456 run_meta.json` and `458 predictions.jsonl`).

**Planned Appendix Structure:** **Appendix A** Candidate acceptance `a_t(B)` Matched-State Replay curves & `KL` diagnostics; **Appendix B** Stage I trajectory diagnostics (`d_t^content` vs `d_t^stop`, InfChat No-Pos0 Bridges, `E7` spillover); **Appendix C** NoveltyBench `Option A` `n=100` calibration & `5`-seed stability (`humans.jsonl` & `val.jsonl`); **Appendix D** $G_q$ heterogeneity breakdowns, `Short32` / qualitative traces & `10`-checkpoint exact revisions.

---

## References (Verified Bibliography — `references_v343.bib`)

- **ACL 2027 Special Theme CFP.** *Homogenization and Knowledge Collapse in LLMs.* ACL 2027 Main Conference Call for Papers.
- **Che, Haque, Xu, Niu, & Zhang (2026).** *Who Gets Unmasked? Sampler-Induced Bias in Diffusion Language Models (`FFS`).* `arXiv:2610.24795`.
- **Fortier et al. (EMNLP 2026).** *Is Convergence Inevitable? Tracing Output Homogeneity Back to Base Models.*
- **Jeon, Jeon, Kim, Kim, & No (2026).** *Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs (`LCR` / `TPP` / `EGI`).* `arXiv:2609.34509`.
- **Jiang, Sourati, Dehghani, et al. (2025).** *Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond).*
- **Li, Dong, Zang, Cao, Wang, & Lin (ICLR 2026).** *Beyond Fixed: Training-Free Variable-Length Denoising for Diffusion Large Language Models (`DAEDAL`).*
- **Ni et al. (ICML 2026).** *The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models.*
- **Nie et al. (2025).** *Large Language Diffusion Models (`LLaDA-8B`).* `arXiv:2502.09992`.
- **Olausson, Jazbec, Wang, Solar-Lezama, Naesseth, Mandt, & Nalisnick (2026).** *A Tale of Two Temperatures: Simple, Efficient, and Diverse Sampling from Diffusion Language Models.* `arXiv:2604.09921`.
- **Qiu, Hu, Ding, Underwood, et al. (2026).** *Revisiting LLM Homogeneity Through a Multidimensional Lens.*
- **Wong et al. (NeurIPS 2024).** *SimpleStrat: Diversifying Language Model Generation with Stratification (`CoverageQA`).*
- **Wu, Wan, Yu, Yang, Huang, Tsang, & You (2026).** *Denoising Time Matters: Diverse Generation in Diffusion Language Models (`TAPS`).* `arXiv:2601.22629`.
- **Yang, Chen, Hu, & Shao (2025).** *Taming Masked Diffusion Language Models via Consistency Trajectory Reinforcement Learning with Fewer Decoding Steps (`EOSER` / `ASS`).* `arXiv:2509.23924`.
- **Ye et al. (2025).** *Dream 7B: Diffusion Large Language Models.* `arXiv:2508.15487`.
- **Yeom et al. (2026).** *Answer First, Reason Later: When Commitment Order Costs Accuracy in Diffusion Language Models.* `arXiv:2608.05687`.
- **Zhang et al. (2025).** *Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity.* `arXiv:2510.01171`.
- **Zhang, Diddee, Holm, Liu, Liu, Samuel, Wang, & Ippolito (COLM 2025).** *NoveltyBench: Evaluating Language Models for Humanlike Diversity.*
