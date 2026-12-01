# Phase A.5 Execution Runbook — Multi-Compute Orchestration (`T4` + `3× Modal` + `Colab CLI`)

> **Goal:** Complete all remaining **Phase A.5** tasks (`Stage 0` → `Stage 1B` → `Stage 2` → `Gate 4: PROBLEM_SCOPE_V3.md`) in **`~3 – 4 hours`** total wall-clock while maximizing throughput across **local Tesla T4**, **3 Modal accounts (`A100-40GB`)**, and **Colab CLI (`200 compute units`)** with zero wasted credit.
> **Companion Specs:** [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md) | [PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md) | [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)

---

## 1. Current Compute Inventory & Strategic Allocation

| Compute Resource | Specs & Current Status | Cached Models? | Strategic Role in **Phase A.5** | Budget Used in A.5 |
| :--- | :--- | :---: | :--- | :---: |
| **Local `Tesla T4`** | `15.36 GB VRAM`, idle (`0%`), direct disk access to repo | **Yes** (`~/.cache/huggingface`) | **(1)** Stage 0 `R1–R2` VRAM & NaN-free smoke gate (`Dream NF4+FP32`)<br>**(2)** `A5-2 / A1`: `a1_dream_inst_nf4_fp32_entropy` (`fm4_30`, `30q`) — matches exact T4 hardware of legacy `A0`<br>**(3)** All CPU coding, `pytest`, `A5-1` CPU re-aggregation, and Gate 4 reporting | **`$0`** (`~25–30 min` GPU) |
| **Modal Account 1 (`tdphuc-work`)** | `A100-40GB`, **`~$25.15 / $30`** free credit left | **Yes** (`Dream-7B`, `Qwen2.5-7B` cached on `diffusion-collapse-bf16`) | **`A5-2` Disentanglement (`BF16+FP32`):** `a2_dream_inst_bf16_fp32_entropy` (`30q`), `a3_dream_inst_bf16_explicit_ltr_s64` (`30q`), `a3_dream_inst_bf16_explicit_ltr_popqa_s16` (`40q`) | **`~$0.80`** (`~20 min`) |
| **Modal Account 2 (`phuclk30`)** | `A100-40GB`, **`~$25.12 / $30`** free credit left | **Yes** (`Dream-7B`, `LLaDA-8B` cached on `diffusion-collapse-bf16`) | **`A5-3` + `A5-4` Dream Suite (`BF16+FP32`):** 4 missing `Dream-Inst` 2×2 Factorial cells (incl. both **`(ON, ON)`** for `entropy` & `maskgit+`) + `Dream-Inst entropy` Decoupled Canvas `(L, T)` (`n=15`) | **`~$1.40`** (`~30–35 min`) |
| **Modal Account 3 (`no1ceboy`)** | `A100-40GB`, **`~$21 / $30`** free credit left | **Yes** (`LLaDA-8B`, `Mistral-7B-v0.3`, `BGE-M3` cached on `diffusion-collapse-bf16`) | **`A5-3` + `A5-4` LLaDA Suite (`BF16+FP32`):** 4 missing `LLaDA-Inst` 2×2 Factorial cells (incl. both **`(ON, ON)`**) + `LLaDA-Inst entropy` Decoupled Canvas `(L, T)` (`n=15`) + **Unified `evaluate_run.py` (`BF16`)** for all new Phase A.5 runs | **`~$1.80`** (`~40–45 min`) |
| **Colab CLI (`200.00 units`)** | `L4 (24GB)` / `A100 (40GB)` via `/home/tuantb/miniconda3/bin/colab` | **No** (fresh VM requires ~10–15 min HF download per model) | **Recommended (Option A): RESERVE all `200 units` for Phase B sweeps & Phase C Full `445q` `BF16`**, where a single 4–6h A100 session amortizes model download and saves `$30–$40` Modal credit.<br>**Optional (Option B):** Offload `A5-4` Decoupled Canvas `(L, T)` (`LLaDA` or `Dream`) to 1 Colab `A100` VM (`~15–20 units`) to cut Modal credit to `~$2.50` and test the Colab workflow early before Phase C. | **`0 units`** *(Option A)* or **`~15–20 units`** *(Option B)* |

> **Why Option A is optimal for Phase A.5:** All 3 Modal accounts already hold cached HF weights on persistent volumes and finish the ENTIRE Phase A.5 GPU workload in **`~35–45 min` wall-clock** for only **`~$4.00` total** out of `~$71` remaining free credit (`Billed Cost = $0.00`). Meanwhile, reserving `200` Colab compute units covers a massive chunk of **Phase B + Phase C Full `445q`**. (If you want to smoke-test `colab run` during Phase A.5 so Phase C has zero surprises, use **Option B** for `A5-4`!)

---

## 2. Step-by-Step Phase A.5 Execution Timeline (`~3 – 4 Hours` Total)

```text
[T+0:00 → T+1:45]  BLOCK 1: Stage 0 Code Fixes, Unit Tests, T4 R2 Gate & CPU A5-1 Re-Aggregation (Local CPU + T4)
[T+1:45 → T+2:30]  BLOCK 2: Parallel GPU Execution — T4 (A1) + 3× Modal A100 (A5-2, A5-3, A5-4) [+ Optional Colab]
[T+2:30 → T+2:50]  BLOCK 3: Sync Phase A.5 Outputs + Unified BF16 Evaluation (Modal no1ceboy)
[T+2:50 → T+3:45]  BLOCK 4: Gate 4 Synthesis — PHASE_A5_REVALIDATION_REPORT.md & Freeze PROBLEM_SCOPE_V3.md
```

---

### BLOCK 1 — Stage 0: Code Integrity, Metrics, Reproducibility & `A5-1` CPU Readout (`~1.5 – 1.75h`, `$0`)

Execute locally (strict TDD order from [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)):

1. **Patch 1 — Sampler Numerical Integrity (`~30m`):**
   - [src/trajectory_logger.py](../../src/trajectory_logger.py#L76): return `logits.float()` in `DreamTrajectoryLogger.logits_hook` (fixes `fp16` `log(probs + 1e-10) = NaN` & `alg_temp > 0` `torch.multinomial` crash).
   - [src/llada_sampler.py](../../src/llada_sampler.py#L49-L68): compute `neg_entropy` with `torch.special.xlogy(probs, probs)`; compute and record raw `T=1.0` softmax (`p_raw`) into `unmask_probs` while sampling from `p_sample (T, top_p)`; add `alg="explicit_ltr"`.
   - [src/model_loader.py](../../src/model_loader.py#L70-L133): add `alg="explicit_ltr"` wrapper for Dream (`A3` control).
2. **Patch 2 — Metrics, Stats & Deterministic Resume (`~30m`):**
   - [src/metrics/fluency.py](../../src/metrics/fluency.py) & [scripts/evaluate_run.py](../../scripts/evaluate_run.py): add `summarize_corpus_ppl_from_nlls(...)` (`corpus_geomean_ppl = exp(mean(all_valid_nlls))` with NLL-space bootstrap CI) + `fourgram_repeat_frac`.
   - [src/metrics/stats.py](../../src/metrics/stats.py) & [scripts/analyze_phase_a.py](../../scripts/analyze_phase_a.py): add `paired_did_permutation_test` (`dLLM` vs `AR`) and `unpaired_diff_permutation_test` (`PopQA Tail` vs `Head`).
   - [scripts/run_benchmark.py](../../scripts/run_benchmark.py#L135-L200): compute deterministic per-item seed from `orig_idx` in `all_items` / `item["id"]` (never `pending` index); wire `--alg explicit_ltr`.
3. **Patch 3 — Unit Tests & Reproducibility Hygiene (`~25m`):**
   - Expand [tests/test_dream_hooks.py](../tests/test_dream_hooks.py) (`entropy`, `topk_margin`, `alg_temp=1.0`, `FP16`/`BF16`/`FP32` NaN check, distribution-sensitive ranking check) + create `tests/test_phase_a5_revalidation.py` (`p_raw` zero-drift check, `corpus_geomean_ppl` Jensen test, DiD test, resume seed invariance).
   - Create pinned `requirements.txt`; replace `/home/tuantb/diffusion_collapse` in all `scripts/*.sh` with dynamic `WORKDIR`.
   - Run verification:
     ```bash
     pytest -q
     grep -rn "/home/tuantb" scripts/ src/ configs/ tests/ || echo "CLEAN: 0 hardcoded paths"
     ```
4. **Gate 1 T4 Smoke Check (`~10m`, local T4):**
   - Run 2-question `Dream-7B-Inst` (`--precision nf4 --alg entropy --split smoke10 --max-items 2`) on local T4 and verify:
     - `peak_vram_gb <= 12.5 GB`
     - `0` NaNs, `rho_ltr < 0.99` (NOT `1.000`!), `alg_temp=1.0` completes cleanly without `CUDA device-side assert`.
5. **Finalize `A5-1` CPU Readout (`~5m`, `$0` GPU):**
   - Run updated `scripts/analyze_phase_a.py` directly on existing [results/phase_a_bf16/all_runs/phase_a_bf16_eval.json](../../results/phase_a_bf16/all_runs/phase_a_bf16_eval.json) to write **`results/phase_a_bf16/phase_a5_bf16_stats.json`** (true `Corpus GeoMean PPL`, `4-gram repeat`, and paired DiD tests across all 35 `BF16` runs).

---

### BLOCK 2 — Parallel GPU Execution Across Local T4 + 3 Modal Accounts (`~35 – 45m` wall-clock, `~$3.5 – $4.0`)

Add the 3 compact Phase A.5 suites to [scripts/modal_phase_a_bf16.py](../../scripts/modal_phase_a_bf16.py) (or a lean sibling `scripts/modal_phase_a5_bf16.py` mounting the exact same `diffusion-collapse-bf16` volume) and launch **all 4 workers simultaneously**:

| Worker | Runs Queued (All using Stage 0 `FP32` sampler + deterministic seeds) | Questions (`K=8`) | Est. Time | Est. Cost |
| :--- | :--- | :---: | :---: | :---: |
| **Local `Tesla T4`** *(tmux)* | `a1_dream_inst_nf4_fp32_entropy` (`Dream-Inst`, `--precision nf4`, `alg=entropy`) | `fm4_30` (`30q`) | `~20–25m` | **`$0`** |
| **Modal `tdphuc-work`** *(`A100-40GB`)* | 1. `a2_dream_inst_bf16_fp32_entropy` (`alg=entropy`)<br>2. `a3_dream_inst_bf16_explicit_ltr_s64` (`alg=explicit_ltr`)<br>3. `a3_dream_inst_bf16_explicit_ltr_popqa_s16` (`PopQA pilot`, `T=16`) | `30q` + `30q` + `40q` | `~20m` | **`~$0.80`** |
| **Modal `phuclk30`** *(`A100-40GB`)* | **Dream 2×2 Factorial (`fm4_30` CovQA+InfChat `20q`):**<br>1. `fact_dream_entropy_eos35_algtemp00`<br>2. **`fact_dream_entropy_eos35_algtemp10` (`ON+ON`)**<br>3. `fact_dream_maskgit_eos00_algtemp10`<br>4. **`fact_dream_maskgit_eos35_algtemp10` (`ON+ON`)**<br>**Dream Decoupled Canvas (`n=15` identical InfChat prompts, `alg=entropy`):**<br>5. Matched `L=T ∈ {32, 64, 128, 256}` (4 runs)<br>6. Fixed `T=64`, `L ∈ {128, 256}` (2 runs; reuses `L=64` from #5!) | `4×20q` + `6×15q` | `~35m` | **`~$1.40`** |
| **Modal `no1ceboy`** *(`A100-40GB`)* | **LLaDA 2×2 Factorial (`fm4_30` CovQA+InfChat `20q`):**<br>1. **`fact_llada_entropy_eos35_algtemp10` (`ON+ON`)**<br>2. `fact_llada_maskgit_eos35_algtemp00`<br>3. `fact_llada_maskgit_eos00_algtemp10`<br>4. **`fact_llada_maskgit_eos35_algtemp10` (`ON+ON`)**<br>**LLaDA Decoupled Canvas (`n=15` identical InfChat prompts, `alg=entropy`):**<br>5. Matched `L=T ∈ {32, 64, 128, 256}` (4 runs)<br>6. Fixed `T=64`, `L ∈ {128, 256}` (2 runs; reuses `L=64` from #5!) | `4×20q` + `6×15q` | `~40m` | **`~$1.50`** |

#### Optional Colab CLI Offload (Option B — Only if desired)
If you want to keep Modal spend even lower (`~$2.50`) and pre-validate Colab CLI ahead of Phase C:
1. Move the **6 LLaDA Decoupled Canvas runs (`n=15`)** from `no1ceboy` to a single Colab `A100` VM via:
   - `colab new` (select A100 runtime) → clone/sync repo & install `requirements.txt` → run a small bash loop calling `scripts/run_benchmark.py --precision bf16` for the 6 canvas configs → `colab download` results to `results/phase_a5/` → release session.
2. Estimated cost: `~15–20 compute units` (leaving `~180 units` for Phase B + C).

---

### BLOCK 3 — Sync & Unified `BF16` Evaluation (`~15 – 20m`, `~$0.40`)

1. Download all completed Phase A.5 folders from the 3 Modal volumes (`tdphuc-work`, `phuclk30`, `no1ceboy`) + local T4 `a1_*` into `results/phase_a5/all_runs/` (`24` new runs total).
2. Upload the `24` new run directories to `no1ceboy` and run **`evaluate_run.py --compute-ppl --precision bf16`** (`Mistral-7B-v0.3 bf16` + `BAAI/bge-m3` with Stage 0's `Corpus GeoMean PPL` + `4-gram repeat`) — takes `~10–12 min` (`~$0.40`).
3. Download `results/phase_a5/phase_a5_eval.json` locally and verify `100%` completion (zero missing IDs, zero NaNs).

---

### BLOCK 4 — Gate 4 Synthesis & Freeze `PROBLEM_SCOPE_V3.md` (`~45 – 60m`, `$0`)

Run CPU analysis combining `results/phase_a_bf16/phase_a5_bf16_stats.json` + `results/phase_a5/phase_a5_eval.json` to emit:

1. **[docs/PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md)** containing 4 clean publication-grade tables:
   - **Table A5-1:** Native `BF16` Twin Control (`Dream/Qwen`, `LLaDA/Llama-3.1`) with `Corpus GeoMean PPL`, `VS_0.5`, `CovQA NormRecall@8` + `Precision@8`, and paired DiD `p_holm`.
   - **Table A5-2:** `A0 vs A1 vs A2 vs A3` Disentanglement proving exact attribution of the legacy `fp16` `NaN` artifact & verifying `NF4+FP32` vs `BF16+FP32`.
   - **Table A5-3:** Full **Symmetric 2×2 Factorial** (`OFF/OFF`, `ON/OFF`, `OFF/ON`, **`ON/ON`**) across both `entropy` & `maskgit+` on both `Dream-Inst` & `LLaDA-Inst` vs `Semi-AR B=32` (`TruncRate`, `4-gram Repeat%`, `Distinct-2`, `VS_0.5`, `Corpus GeoMean PPL`, `CovQA NormRecall@8` & `Precision@8`).
   - **Table A5-4:** Decoupled Canvas `(L, T)` (`n=15` identical prompts, `TruncRate` & `ActLen`) confirming or retracting the Canvas Length Trap + concise **FM-3 Negative Control** summary (`PopQA Full 200q BF16`).
2. **[docs/PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md)** locking:
   - The final ACL 2027 Special Theme problem statement & diagnostic arc (*The Diffusion Homogenization Paradox*).
   - The exact quantitative gap left by naive `(ON, ON)` and `Semi-AR B=32` that **Phase B** must beat under strict **iso-NFE**.

---

## 3. Execution Guardrails & Failure Fallbacks

- **Budget cap:** Total Phase A.5 Modal spend is capped at **`<= $6.00`** across all 3 accounts combined (each account stays `<= $10 / $30` used, guaranteeing `$0.00` billed cost and reserving `~$66+` Modal credit + `200` Colab units for Phase B & Phase C).
- **Resumability:** Every Modal/T4/Colab task calls `scripts/run_benchmark.py` with atomic per-question JSONL flushing and Stage 0 deterministic `item_id` seeds — any preemption resumes cleanly with zero seed drift.
- **No premature Phase B:** Even if `(ON, ON)` looks strong during Block 2, finish Block 3–4 and review Gate 4 before writing any Phase B sampler code.
