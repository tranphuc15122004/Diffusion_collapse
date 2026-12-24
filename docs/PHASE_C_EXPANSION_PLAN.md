# Phase C 3-Priority Experimental Expansion Plan

Status: ready to execute (Wave 1A requires **0 GB** extra disk and can run immediately; Waves 1B/2/3 auto-check free disk before downloading new checkpoints).

## Verified Model Checkpoints & HF Access

| Key | HF ID | SHA | Arch | Prompt Mode | Cache / Access |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dream` | `Dream-org/Dream-v0-Instruct-7B` | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` | `dream` | `chat_template` | Cached locally |
| `llada` | `GSAI-ML/LLaDA-8B-Instruct` | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `llada` | `chat_template` | Cached locally |
| `qwen_inst` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `ar` | `chat_template` | Accessible (`gated=False`, ~15 GB) |
| `dream_base` | `Dream-org/Dream-v0-Base-7B` | `6572adb5535263e4d1a337b56942ba48b6dee2a9` | `dream` | `unified_fewshot` | Accessible (`gated=False`, ~15 GB) |
| `llada_base` | `GSAI-ML/LLaDA-8B-Base` | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` | `llada` | `unified_fewshot` | Accessible (`gated=False`, ~16 GB) |
| `qwen_base` | `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` | `ar` | `unified_fewshot` | Accessible (`gated=False`, ~15 GB) |
| `llama_inst` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | local (`revision: null`) | `ar` | `chat_template` | On B200 shared dir (`/workspace/storage-shared/models/Llama-3.1-8B-Instruct`) |
| `llama_base` | `meta-llama/Meta-Llama-3.1-8B` | local (`revision: null`) | `ar` | `unified_fewshot` | On B200 shared dir (`/workspace/storage-shared/models/Llama-3.1-8B`) |

> **Gated model note:** `meta-llama/Meta-Llama-3.1-8B-Instruct` and `meta-llama/Meta-Llama-3.1-8B` return `403 GatedRepoError` for the local HF token, so local RTX 3090 runs use Qwen-only AR twins (`phase_c_ar_ref`, `phase_c_base_ar_covqa`). On server B200, both weights are already present under `/workspace/storage-shared/models/`, and `scripts/run_phase_c_expansion_b200.sh` auto-detects them (`INCLUDE_LLAMA=auto`) to run the dual-twin presets `phase_c_ar_ref_b200` and `phase_c_base_ar_covqa_b200` (240 jobs total vs. 224 Qwen-only).

## Expansion Matrix

All runs use `bf16`, `K=8`, `top_p=0.95`, seeds `404, 505`, `batch_size_qa=8`, `batch_size_open=8`.

### Wave 1 — Close Phase C Main Table (`T=0.6`, `results/official_baselines_b200/phase_c/`)
- **Wave 1A (`0 GB` extra disk, offline)**:
  - Models: `dream`, `llada`
  - Datasets: `coverageqa` (`test_unseen`, 95q, 64 tok / 32 steps), `infinity_chat100` (`test_unseen`, 50q, 128 tok / 64 steps), `short_suite` (`short_test`, 30q, 64 tok / 32 steps)
  - Arms (proposed, `--allow-proposed-on-phase-c`): `m3_rac318`, `rcd05`, `lfstart2`, `lf_hnr`
  - Jobs: `2 × 3 × 4 × 2 = 48` (~11h RTX 3090) + BGE-M3 analyze (GPU 1) + bundle package.
- **Wave 1B (`>= 18 GB` free disk required)**:
  - Model: `qwen_inst` (`ar_sample`, `T=0.6`, `chat_template`)
  - Datasets: `coverageqa`, `infinity_chat100`, `short_suite`
  - Jobs: `1 × 3 × 1 × 2 = 6` (~10m RTX 3090) + BGE-M3 analyze + bundle package.

### Wave 2 — `T=1.0` Expansion on Instruct (`results/official_baselines_b200/phase_c_t10/`)
- **Diffusion Instruct (`T=1.0, rank_temperature=1.0`, `chat_template`)**:
  - Models: `dream`, `llada`
  - Datasets: `coverageqa`, `infinity_chat100`, `short_suite`
  - Core baselines/ref (5): `official_tlc`, `egi_paper`, `official_taps`, `official_eoser`, `b0_det`
  - Proposed (3): `m3_rac318`, `rcd05`, `lf_hnr`
  - Jobs: `2 × 3 × 8 × 2 = 96` (~21h RTX 3090).
- **AR Reference (`T=1.0`, `chat_template`)**:
  - Model: `qwen_inst` (`ar_sample`)
  - Jobs: `1 × 3 × 1 × 2 = 6` (~10m RTX 3090) + BGE-M3 analyze + bundle package.

### Wave 3 — Base Models on `CoverageQA test_unseen` (`unified_fewshot`)
- **Why CoverageQA-only / `unified_fewshot`**: Base checkpoints lack chat templates and instruction tuning for `short_suite`.
- **`phase_c_base/` (`T=0.6`)**:
  - `dream_base`, `llada_base`: `official_tlc`, `egi_paper`, `official_taps`, `official_eoser`, `b0_det`, `m3_rac318`, `rcd05`, `lf_hnr` (`2 × 1 × 8 × 2 = 32` jobs)
  - `qwen_base`: `ar_sample` (`1 × 1 × 1 × 2 = 2` jobs)
  - Total: **34 jobs** (~6.5h RTX 3090) + analyze + bundle package.
- **`phase_c_base_t10/` (`T=1.0, rank_temperature=1.0`)**:
  - Same 34 jobs at `T=1.0` (~6.5h RTX 3090) + analyze + bundle package.
- **Disk requirement**: `>= 32 GB` free before Wave 3 downloads `Dream-v0-Base-7B` + `LLaDA-8B-Base` (and `>= 18 GB` if `Qwen2.5-7B` is not yet cached).

## Usage

```bash
# Preview exact job matrix across all 3 waves
bash scripts/run_phase_c_expansion.sh dry-run

# Launch Wave 1A immediately in tmux (0 GB extra disk)
tmux new-session -d -s phase_c_exp "bash scripts/run_phase_c_expansion.sh wave1a; echo '[DONE] rc='\$?; exec bash"

# After clearing disk space, run Wave 1B, Wave 2, Wave 3 (or all)
tmux new-session -d -s phase_c_exp "bash scripts/run_phase_c_expansion.sh all; echo '[DONE] rc='\$?; exec bash"
```

## Running on Server B200 (Offline)

Server B200 (`textsum-vdt12-4-0-2`, isolated workspace `/workspace/storage-shared/nlp/users/phuctd8/temp`) already holds `Dream-*`/`LLaDA-*`/`bge-m3` under `/workspace/storage-shared/nlp/users/phuctd8/models` and `Qwen2.5-7B*`/`Llama-3.1-8B*` under `/workspace/storage-shared/models` (see [B200_SERVER_PATHS.md](B200_SERVER_PATHS.md)).

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/temp
. env_b200.sh
git pull

# 1. Verify offline files, model dirs, CUDA/BF16 runtime, and GPU/disk status
bash scripts/run_phase_c_expansion_b200.sh preflight

# 2. Preview exact job matrix (auto-enables Llama-3.1 if present: 240 jobs; else 224)
bash scripts/run_phase_c_expansion_b200.sh dry-run

# 3. Launch full expansion in tmux (2 parallel workers on GPU 0; use WORKERS_PER_GPU=4 on dedicated B200, or GPUS=0,1 on 2 GPUs)
tmux new -s phase_c_exp
GPUS=0 WORKERS_PER_GPU=2 bash scripts/run_phase_c_expansion_b200.sh all
```

`all` automatically restores the 96 already-completed Phase C `T=0.6` baseline rollouts from `official_baselines_phase_c_bundle.tar.gz` (non-destructively with `--skip-old-files`), skips any finished job on resume, scores all 4 result folders offline with `bge-m3`, and packages each bundle. Use `bash scripts/run_phase_c_expansion_b200.sh status` to check progress or `smoke` for a fast 2-item offline check.

## Policy & Provenance Guarantees
- `third_party/` remains untouched and verified via SHA-256 manifest test.
- Presets containing `phase_c` in `configs/official_baselines_b200.yaml` include only `phase_c_allowed: true` arms; proposed arms require explicit `--allow-proposed-on-phase-c`.
- Existing `config_hash` values for `m3_rac318`, `rcd05`, `b0_det`, and all official baselines are unchanged.
- `run_official_baselines_b200.py` automatically skips any job whose output directory is already complete, so interrupted runs resume cleanly.
