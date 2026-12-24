#!/usr/bin/env bash
# Balanced dual-GPU runner for the 224-job Phase C 3-priority expansion (Option 2, OOM-hardened).
# GPU 0 (RTX 3090 24 GiB): 134 jobs — all proposed arms (m3/rcd05/lfstart2/lf_hnr, bsz=8/8)
#   + ALL official_eoser jobs + heavy infchat jobs (dream b0_det, llada b0_det/egi_paper).
# GPU 1 (RTX A4000 15.73 GiB): 90 jobs — verified bf16 VRAM-safe tlc/taps/egi/b0_det + all AR refs.
#
# Usage:
#   bash scripts/run_phase_c_dual_gpu.sh {dry-run|prefetch|run}

set -euo pipefail

mode="${1:-dry-run}"
script=$(readlink -f "$0")
repo_root=$(cd "$(dirname "$script")/.." && pwd)
cd "$repo_root"

PY="${PYTHON_EXE:-/home/hust/Phuc/temp2/.venv_3090/bin/python}"
CONFIG="configs/official_baselines_b200.yaml"
OUT_BASE="${OUT_BASE:-$repo_root/results/official_baselines_b200}"
MASTER_LOG="$OUT_BASE/dual_master.log"
LOG0="$OUT_BASE/dual_gpu0.log"
LOG1="$OUT_BASE/dual_gpu1.log"
DRY_FLAG=()
[[ "$mode" == "dry-run" ]] && DRY_FLAG=(--dry-run)

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUT_BASE"

log() {
    local msg
    msg="$(date -u +%Y-%m-%dT%H:%M:%SZ) [DUAL_MASTER] $*"
    if [[ "$mode" == "dry-run" ]]; then
        echo "$msg"
    else
        echo "$msg" | tee -a "$MASTER_LOG"
    fi
}

prefetch_models() {
    log "Prefetching uncached HF model snapshots sequentially (prevents multi-GPU download race)..."
    local avail_gb
    avail_gb=$(df -BG --output=avail "$repo_root" | tail -n 1 | tr -dc '0-9')
    log "Free disk space: ${avail_gb}G"

    "$PY" - << 'PYEOF'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

models = [
    ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    ("Dream-org/Dream-v0-Base-7B", "6572adb5535263e4d1a337b56942ba48b6dee2a9"),
    ("GSAI-ML/LLaDA-8B-Base", "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"),
    ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
]
hub = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
missing = []
for repo, rev in models:
    snap = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if snap.is_dir() and any(snap.glob("*.safetensors")):
        print(f"CACHED  {repo}@{rev[:12]}", flush=True)
    else:
        missing.append((repo, rev))

if missing:
    free_gb = shutil.disk_usage(hub if hub.exists() else Path.home()).free / (1024 ** 3)
    need_gb = 15.5 * len(missing)
    print(f"Missing {len(missing)} models (est ~{need_gb:.0f} GiB), free={free_gb:.1f} GiB", flush=True)
    if free_gb < need_gb + 3.0:
        raise SystemExit(f"Insufficient disk space: free={free_gb:.1f} GiB < required={need_gb + 3.0:.1f} GiB")

for repo, rev in missing:
    print(f"DOWNLOADING {repo}@{rev[:12]} ...", flush=True)
    snapshot_download(
        repo_id=repo,
        revision=rev,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.py", "*.txt", "*.tiktoken", "vocab.*", "merges.*"],
        ignore_patterns=["*.bin", "*.pt", "*.pth", "original/*"],
    )
    print(f"DONE    {repo}@{rev[:12]}", flush=True)
PYEOF
    log "All required models cached locally."
}

run_cmd() {
    local gpu="$1"
    local log_file="$2"
    shift 2
    if [[ "$mode" == "dry-run" ]]; then
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" scripts/run_official_baselines_b200.py \
            --config "$CONFIG" --gpus "$gpu" --status-tag "gpu${gpu}" --python "$PY" \
            "$@" "${DRY_FLAG[@]}"
    else
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [GPU${gpu}] CMD: $*" >> "$log_file"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" scripts/run_official_baselines_b200.py \
            --config "$CONFIG" --gpus "$gpu" --status-tag "gpu${gpu}" --python "$PY" \
            "$@" >> "$log_file" 2>&1
    fi
}

worker_gpu0() {
    # Total: 48 + 36 + 4 + 6 + 8 + 12 + 4 + 12 + 4 = 134 jobs (bsz=8/8 on RTX 3090 24 GiB)
    # Wave 1A: Instruct T=0.6 proposed (48 jobs)
    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c --models dream,llada \
        --arms m3_rac318,rcd05,lfstart2,lf_hnr --allow-proposed-on-phase-c \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c"

    # Wave 2: Instruct T=1.0 proposed + heavy infchat + ALL official_eoser (54 jobs)
    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_t10 --models dream,llada \
        --arms m3_rac318,rcd05,lf_hnr --allow-proposed-on-phase-c \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_t10 --models dream --datasets infinity_chat100 \
        --arms b0_det,official_eoser --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_t10 --models llada --datasets infinity_chat100 \
        --arms b0_det,egi_paper,official_eoser --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_t10 --models dream,llada --datasets coverageqa,short_suite \
        --arms official_eoser --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_t10"

    # Wave 3: Base CoverageQA T=0.6 proposed + ALL base eoser (16 jobs)
    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_base_covqa --models dream_base,llada_base \
        --arms m3_rac318,rcd05,lf_hnr --allow-proposed-on-phase-c \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_base"

    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_base_covqa --models dream_base,llada_base \
        --arms official_eoser --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_base"

    # Wave 3: Base CoverageQA T=1.0 proposed + ALL base eoser (16 jobs)
    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_base_covqa --models dream_base,llada_base \
        --arms m3_rac318,rcd05,lf_hnr --allow-proposed-on-phase-c \
        --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_base_t10"

    run_cmd 0 "$LOG0" \
        --preset baselines_phase_c_base_covqa --models dream_base,llada_base \
        --arms official_eoser --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_base_t10"
}

worker_gpu1() {
    # Total: 6 + (8+8+6+12+4+4+6) + (4+4+6+2+2) + (4+4+6+2+2) = 90 jobs (verified VRAM-safe on A4000)
    # Note: short_suite uses batch_size_open in run_benchmark.py, so set both qa/open to safe bsz.

    # Wave 1B: Qwen2.5-7B-Instruct AR reference (T=0.6) — 6 jobs (already DONE)
    run_cmd 1 "$LOG1" \
        --preset phase_c_ar_ref --batch-size-qa 8 --batch-size-open 8 \
        --out-root "$OUT_BASE/phase_c"

    # Wave 2: Instruct T=1.0 — 48 jobs
    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_t10 --models dream --datasets coverageqa,short_suite \
        --arms official_tlc,egi_paper \
        --batch-size-qa 4 --batch-size-open 4 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_t10 --models dream --datasets coverageqa,short_suite \
        --arms official_taps,b0_det \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_t10 --models dream --datasets infinity_chat100 \
        --arms official_tlc,official_taps,egi_paper \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_t10 --models llada --datasets coverageqa,short_suite \
        --arms official_tlc,official_taps,egi_paper \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_t10 --models llada --datasets coverageqa,short_suite \
        --arms b0_det --batch-size-qa 1 --batch-size-open 1 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_t10 --models llada --datasets infinity_chat100 \
        --arms official_tlc,official_taps \
        --batch-size-qa 1 --batch-size-open 1 --out-root "$OUT_BASE/phase_c_t10"

    run_cmd 1 "$LOG1" \
        --preset phase_c_ar_ref --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_t10"

    # Wave 3: Base CoverageQA T=0.6 — 18 jobs
    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models dream_base \
        --arms official_tlc,egi_paper \
        --batch-size-qa 4 --batch-size-open 4 --out-root "$OUT_BASE/phase_c_base"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models dream_base \
        --arms official_taps,b0_det \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_base"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models llada_base \
        --arms official_tlc,official_taps,egi_paper \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_base"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models llada_base \
        --arms b0_det --batch-size-qa 1 --batch-size-open 1 --out-root "$OUT_BASE/phase_c_base"

    run_cmd 1 "$LOG1" \
        --preset phase_c_base_ar_covqa --batch-size-qa 8 --batch-size-open 8 \
        --out-root "$OUT_BASE/phase_c_base"

    # Wave 3: Base CoverageQA T=1.0 — 18 jobs
    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models dream_base \
        --arms official_tlc,egi_paper \
        --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 4 --batch-size-open 4 --out-root "$OUT_BASE/phase_c_base_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models dream_base \
        --arms official_taps,b0_det \
        --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_base_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models llada_base \
        --arms official_tlc,official_taps,egi_paper \
        --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 2 --batch-size-open 2 --out-root "$OUT_BASE/phase_c_base_t10"

    run_cmd 1 "$LOG1" \
        --preset baselines_phase_c_base_covqa --models llada_base \
        --arms b0_det --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 1 --batch-size-open 1 --out-root "$OUT_BASE/phase_c_base_t10"

    run_cmd 1 "$LOG1" \
        --preset phase_c_base_ar_covqa --temperature 1.0 --rank-temperature 1.0 \
        --batch-size-qa 8 --batch-size-open 8 --out-root "$OUT_BASE/phase_c_base_t10"
}

analyze_all() {
    for sub in phase_c phase_c_t10 phase_c_base phase_c_base_t10; do
        local d="$OUT_BASE/$sub"
        log "Analyzing (BGE-M3 on GPU 1): $d"
        CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            "$PY" scripts/analyze_official_baselines.py \
            --results-dir "$d" --split-mode phase_c --k 8 --device cuda \
            >> "$MASTER_LOG" 2>&1
        log "Packaging bundle: $d"
        OUT_ROOT="$d" PYTHON_EXE="$PY" \
            bash scripts/run_official_baselines_b200.sh package >> "$MASTER_LOG" 2>&1
    done
}

case "$mode" in
    dry-run)
        echo "=== WORKER GPU 0 ==="
        worker_gpu0
        echo "=== WORKER GPU 1 ==="
        worker_gpu1
        ;;
    prefetch)
        prefetch_models
        ;;
    run)
        log "=== DUAL-GPU EXPANSION RESUME (OOM-hardened: GPU0=134, GPU1=90) ==="
        prefetch_models
        [[ -f "$LOG0" ]] && mv "$LOG0" "${LOG0}.prev"
        [[ -f "$LOG1" ]] && mv "$LOG1" "${LOG1}.prev"
        : > "$LOG0"
        : > "$LOG1"
        worker_gpu0 &
        PID0=$!
        worker_gpu1 &
        PID1=$!
        log "Launched worker_gpu0 PID=$PID0 (log: $LOG0) and worker_gpu1 PID=$PID1 (log: $LOG1)"
        rc0=0; rc1=0
        wait "$PID0" || rc0=$?
        log "worker_gpu0 exited rc=$rc0"
        wait "$PID1" || rc1=$?
        log "worker_gpu1 exited rc=$rc1"
        if [[ "$rc0" -ne 0 || "$rc1" -ne 0 ]]; then
            log "ERROR: One or both workers failed (rc0=$rc0, rc1=$rc1). Check $LOG0 and $LOG1."
            exit 1
        fi
        analyze_all
        log "=== DUAL-GPU EXPANSION COMPLETE (rc0=0, rc1=0) ==="
        ;;
    *)
        echo "Usage: $0 {dry-run|prefetch|run}" >&2
        exit 2
        ;;
esac
