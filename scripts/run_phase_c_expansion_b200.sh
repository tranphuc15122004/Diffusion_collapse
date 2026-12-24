#!/usr/bin/env bash
# Offline B200 runner for the 3-priority Phase C experimental expansion.
# Designed for the isolated B200 workspace:
#   - Repo:          /workspace/storage-shared/nlp/users/phuctd8/temp/Diffusion_collapse-main
#   - User models:   /workspace/storage-shared/nlp/users/phuctd8/models
#   - Shared models: /workspace/storage-shared/models
#   - Python venv:   /workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv
#
# Usage:
#   bash scripts/run_phase_c_expansion_b200.sh \
#     {preflight|dry-run|smoke|restore-baselines|wave1a|wave1b|wave1|wave2|wave3|all|analyze|status}

set -euo pipefail

mode="${1:-dry-run}"
script=$(readlink -f "$0")
repo_root=$(cd "$(dirname "$script")/.." && pwd)
cd "$repo_root"

resolve_python() {
    if [[ -n "${PYTHON_EXE:-}" ]]; then
        echo "$PYTHON_EXE"
    elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
        echo "${VIRTUAL_ENV}/bin/python"
    elif [[ -x "/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python" ]]; then
        echo "/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"
    else
        command -v python3 || command -v python
    fi
}

PY="$(resolve_python)"
CONFIG="configs/official_baselines_b200.yaml"
B200_MODELS_DIR="${B200_MODELS_DIR:-/workspace/storage-shared/nlp/users/phuctd8/models}"
B200_SHARED_MODELS_DIR="${B200_SHARED_MODELS_DIR:-/workspace/storage-shared/models}"
OUT_BASE="${OUT_BASE:-$repo_root/results/official_baselines_b200}"
GPUS="${GPUS:-0}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
BATCH_SIZE_QA="${BATCH_SIZE_QA:-8}"
BATCH_SIZE_OPEN="${BATCH_SIZE_OPEN:-8}"
INCLUDE_LLAMA="${INCLUDE_LLAMA:-auto}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DRY_FLAG=()
[[ "$mode" == "dry-run" ]] && DRY_FLAG=(--dry-run)

log() {
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [B200_PHASE_C_EXP] $*"
}

if ! [[ "$WORKERS_PER_GPU" =~ ^[1-9][0-9]*$ ]]; then
    log "ERROR: WORKERS_PER_GPU must be a positive integer (got '$WORKERS_PER_GPU')" >&2
    exit 2
fi

expand_gpus() {
    local -a raw expanded=()
    local g i
    IFS=',' read -r -a raw <<< "$GPUS"
    for g in "${raw[@]}"; do
        g="${g// /}"
        [[ -z "$g" ]] && continue
        for ((i = 0; i < WORKERS_PER_GPU; i++)); do
            expanded+=("$g")
        done
    done
    local IFS=','
    echo "${expanded[*]}"
}

first_gpu() {
    local -a raw
    IFS=',' read -r -a raw <<< "$GPUS"
    echo "${raw[0]// /}"
}

resolve_include_llama() {
    case "$INCLUDE_LLAMA" in
        1|true|yes)
            echo 1
            ;;
        0|false|no)
            echo 0
            ;;
        auto)
            if [[ -d "$B200_SHARED_MODELS_DIR/Llama-3.1-8B-Instruct" \
               && -d "$B200_SHARED_MODELS_DIR/Llama-3.1-8B" ]]; then
                echo 1
            else
                echo 0
            fi
            ;;
        *)
            log "ERROR: INCLUDE_LLAMA must be auto, 0, or 1 (got '$INCLUDE_LLAMA')" >&2
            exit 2
            ;;
    esac
}

DISPATCH_GPUS="$(expand_gpus)"
ANALYZE_GPU="$(first_gpu)"
USE_LLAMA="$(resolve_include_llama)"

AR_INSTRUCT_PRESET="phase_c_ar_ref"
AR_BASE_PRESET="phase_c_base_ar_covqa"
if [[ "$USE_LLAMA" -eq 1 ]]; then
    AR_INSTRUCT_PRESET="phase_c_ar_ref_b200"
    AR_BASE_PRESET="phase_c_base_ar_covqa_b200"
fi

run_preflight() {
    log "=== Preflight Check (offline B200) ==="
    log "repo_root=$repo_root"
    log "python=$PY"
    log "gpus=$GPUS workers_per_gpu=$WORKERS_PER_GPU -> dispatch=$DISPATCH_GPUS"
    log "models_dir=$B200_MODELS_DIR"
    log "shared_models_dir=$B200_SHARED_MODELS_DIR"
    log "include_llama=$USE_LLAMA (setting=$INCLUDE_LLAMA) | presets=($AR_INSTRUCT_PRESET, $AR_BASE_PRESET)"
    log "batch_size_qa=$BATCH_SIZE_QA batch_size_open=$BATCH_SIZE_OPEN"

    local missing=0
    local req_files=(
        "third_party/MANIFEST.json"
        "$CONFIG"
        "data/frozen/coverageqa.jsonl"
        "data/frozen/infinity_chat100.jsonl"
        "data/short_answer_suite.jsonl"
        "data/short_test_30.jsonl"
    )
    local f
    for f in "${req_files[@]}"; do
        if [[ -f "$f" ]]; then
            echo "  [OK] file: $f"
        else
            echo "  [MISSING] file: $f" >&2
            missing=1
        fi
    done

    local user_models=(
        "Dream-v0-Instruct-7B"
        "LLaDA-8B-Instruct"
        "Dream-v0-Base-7B"
        "LLaDA-8B-Base"
        "bge-m3"
    )
    local shared_models=(
        "Qwen2.5-7B-Instruct"
        "Qwen2.5-7B"
    )
    if [[ "$USE_LLAMA" -eq 1 ]]; then
        shared_models+=("Llama-3.1-8B-Instruct" "Llama-3.1-8B")
    fi

    local m
    for m in "${user_models[@]}"; do
        if [[ -d "$B200_MODELS_DIR/$m" ]]; then
            echo "  [OK] user model: $B200_MODELS_DIR/$m"
        else
            echo "  [MISSING] user model: $B200_MODELS_DIR/$m" >&2
            missing=1
        fi
    done
    for m in "${shared_models[@]}"; do
        if [[ -d "$B200_SHARED_MODELS_DIR/$m" ]]; then
            echo "  [OK] shared model: $B200_SHARED_MODELS_DIR/$m"
        else
            echo "  [MISSING] shared model: $B200_SHARED_MODELS_DIR/$m" >&2
            missing=1
        fi
    done

    if [[ -d "$B200_SHARED_MODELS_DIR/Llama-3.1-8B-Instruct" && -d "$B200_SHARED_MODELS_DIR/Llama-3.1-8B" ]]; then
        echo "  [INFO] Llama-3.1 twin AR weights detected in shared dir."
    else
        echo "  [INFO] Llama-3.1 twin AR weights not detected (Qwen-only AR twin)."
    fi

    if [[ ! -x "$PY" ]]; then
        echo "  [MISSING] python executable: $PY" >&2
        missing=1
    else
        "$PY" - << 'PYEOF' || missing=1
import torch
import transformers
assert torch.cuda.is_available(), "CUDA is not available"
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
a = torch.randn((4, 8, 16), device="cuda:0", dtype=torch.bfloat16)
_ = a @ a.transpose(-1, -2)
print(
    f"  [OK] runtime: GPU0={name} (sm_{cap[0]}{cap[1]}, {total_gb:.1f} GiB) | "
    f"torch={torch.__version__} | cuda={torch.version.cuda} | transformers={transformers.__version__}"
)
PYEOF
    fi

    echo "  [INFO] disk free: $(df -h --output=avail "$repo_root" | tail -n 1 | xargs)"
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "  [INFO] nvidia-smi:"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader | sed 's/^/    /'
    fi

    if [[ "$missing" -ne 0 ]]; then
        log "ERROR: Preflight failed. Fix missing assets above before launching." >&2
        exit 2
    fi
    log "Preflight OK."
}

restore_baselines() {
    local out_dir="$OUT_BASE/phase_c"
    local bundle="$out_dir/official_baselines_phase_c_bundle.tar.gz"
    if [[ ! -f "$bundle" ]]; then
        log "No baseline bundle found at $bundle (skipping restore-baselines)."
        return 0
    fi
    mkdir -p "$out_dir"
    if tar -tzf "$bundle" rollout >/dev/null 2>&1; then
        log "Restoring existing Phase C rollout dirs from $bundle (non-destructive --skip-old-files)..."
        tar -xzf "$bundle" -C "$out_dir" --skip-old-files rollout
        local n_done
        n_done=$(find "$out_dir/rollout" -maxdepth 2 -name run_meta.json 2>/dev/null | wc -l | xargs)
        log "Restored baseline rollouts present in $out_dir/rollout: $n_done"
    else
        log "Bundle $bundle has no 'rollout' prefix (skipping restore-baselines)."
    fi
}

run_b200_cmd() {
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --models-dir "$B200_MODELS_DIR" \
        --shared-models-dir "$B200_SHARED_MODELS_DIR" \
        --gpus "$DISPATCH_GPUS" \
        --batch-size-qa "$BATCH_SIZE_QA" \
        --batch-size-open "$BATCH_SIZE_OPEN" \
        --python "$PY" \
        "$@" \
        "${DRY_FLAG[@]}"
}

run_analyze_and_package() {
    local out_dir="$1"
    [[ "$mode" == "dry-run" ]] && return 0
    if [[ ! -d "$out_dir/rollout" ]]; then
        log "No rollout directory at $out_dir/rollout (skipping analyze/package)."
        return 0
    fi
    log "Analyzing (offline BGE-M3 on GPU $ANALYZE_GPU): $out_dir"
    CUDA_VISIBLE_DEVICES="$ANALYZE_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$PY" scripts/analyze_official_baselines.py \
        --results-dir "$out_dir" --split-mode phase_c --k 8 --device cuda
    log "Packaging bundle: $out_dir"
    OUT_ROOT="$out_dir" PYTHON_EXE="$PY" \
        bash scripts/run_official_baselines_b200.sh package
}

run_smoke() {
    local out_dir="$OUT_BASE/smoke_b200_expansion"
    log "=== Smoke Verification (dream lf_hnr + qwen_inst ar_sample, max_items=2, k=4) ==="
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --models-dir "$B200_MODELS_DIR" \
        --shared-models-dir "$B200_SHARED_MODELS_DIR" \
        --preset baselines_phase_c \
        --models dream \
        --datasets coverageqa \
        --arms lf_hnr \
        --allow-proposed-on-phase-c \
        --gpus "$ANALYZE_GPU" \
        --batch-size-qa 4 \
        --batch-size-open 4 \
        --out-root "$out_dir" \
        --status-tag smoke_dream \
        --smoke \
        --python "$PY"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --models-dir "$B200_MODELS_DIR" \
        --shared-models-dir "$B200_SHARED_MODELS_DIR" \
        --preset "$AR_INSTRUCT_PRESET" \
        --datasets coverageqa \
        --gpus "$ANALYZE_GPU" \
        --batch-size-qa 4 \
        --batch-size-open 4 \
        --out-root "$out_dir" \
        --status-tag smoke_ar \
        --smoke \
        --python "$PY"
    log "Smoke OK: $out_dir"
}

run_wave1a() {
    local out_dir="$OUT_BASE/phase_c"
    log "=== Wave 1A: Instruct T=0.6 proposed arms (48 jobs) ==="
    run_b200_cmd \
        --preset baselines_phase_c \
        --models dream,llada \
        --arms m3_rac318,rcd05,lfstart2,lf_hnr \
        --allow-proposed-on-phase-c \
        --status-tag wave1a \
        --out-root "$out_dir"
    run_analyze_and_package "$out_dir"
}

run_wave1b() {
    local out_dir="$OUT_BASE/phase_c"
    log "=== Wave 1B: Instruct T=0.6 AR twin ($AR_INSTRUCT_PRESET) ==="
    run_b200_cmd \
        --preset "$AR_INSTRUCT_PRESET" \
        --status-tag wave1b \
        --out-root "$out_dir"
    run_analyze_and_package "$out_dir"
}

run_wave2() {
    local out_dir="$OUT_BASE/phase_c_t10"
    log "=== Wave 2: Instruct T=1.0 expansion (96 diff + AR twin $AR_INSTRUCT_PRESET) ==="
    run_b200_cmd \
        --preset baselines_phase_c_t10 \
        --arms official_tlc,egi_paper,official_taps,official_eoser,b0_det,m3_rac318,rcd05,lf_hnr \
        --allow-proposed-on-phase-c \
        --status-tag wave2_diff \
        --out-root "$out_dir"
    run_b200_cmd \
        --preset "$AR_INSTRUCT_PRESET" \
        --temperature 1.0 \
        --rank-temperature 1.0 \
        --status-tag wave2_ar \
        --out-root "$out_dir"
    run_analyze_and_package "$out_dir"
}

run_wave3() {
    local out_t06="$OUT_BASE/phase_c_base"
    local out_t10="$OUT_BASE/phase_c_base_t10"
    log "=== Wave 3: Base models on CoverageQA test_unseen (unified_fewshot, T=0.6 & T=1.0, AR=$AR_BASE_PRESET) ==="

    run_b200_cmd \
        --preset baselines_phase_c_base_covqa \
        --arms official_tlc,egi_paper,official_taps,official_eoser,b0_det,m3_rac318,rcd05,lf_hnr \
        --allow-proposed-on-phase-c \
        --status-tag wave3_t06_diff \
        --out-root "$out_t06"
    run_b200_cmd \
        --preset "$AR_BASE_PRESET" \
        --status-tag wave3_t06_ar \
        --out-root "$out_t06"
    run_analyze_and_package "$out_t06"

    run_b200_cmd \
        --preset baselines_phase_c_base_covqa \
        --arms official_tlc,egi_paper,official_taps,official_eoser,b0_det,m3_rac318,rcd05,lf_hnr \
        --allow-proposed-on-phase-c \
        --temperature 1.0 \
        --rank-temperature 1.0 \
        --status-tag wave3_t10_diff \
        --out-root "$out_t10"
    run_b200_cmd \
        --preset "$AR_BASE_PRESET" \
        --temperature 1.0 \
        --rank-temperature 1.0 \
        --status-tag wave3_t10_ar \
        --out-root "$out_t10"
    run_analyze_and_package "$out_t10"
}

run_analyze_all() {
    local sub d
    for sub in phase_c phase_c_t10 phase_c_base phase_c_base_t10; do
        d="$OUT_BASE/$sub"
        if [[ -d "$d/rollout" ]]; then
            run_analyze_and_package "$d"
        else
            log "Skipping $d (no rollout/ directory)."
        fi
    done
}

run_status() {
    log "=== Status ($OUT_BASE) ==="
    local sub d n_meta n_pred
    for sub in phase_c phase_c_t10 phase_c_base phase_c_base_t10; do
        d="$OUT_BASE/$sub"
        if [[ -d "$d/rollout" ]]; then
            n_meta=$(find "$d/rollout" -maxdepth 2 -name run_meta.json 2>/dev/null | wc -l | xargs)
            n_pred=$(find "$d/rollout" -maxdepth 2 -name predictions.jsonl 2>/dev/null | wc -l | xargs)
            printf "  %-18s | run_meta=%3s | predictions=%3s | report=%s\n" \
                "$sub" "$n_meta" "$n_pred" \
                "$([[ -f "$d/OFFICIAL_BASELINES_REPORT.md" ]] && echo yes || echo no)"
        else
            printf "  %-18s | (not started)\n" "$sub"
        fi
    done
}

case "$mode" in
    preflight)
        run_preflight
        ;;
    dry-run)
        run_wave1a
        run_wave1b
        run_wave2
        run_wave3
        ;;
    smoke)
        run_smoke
        ;;
    restore-baselines)
        restore_baselines
        ;;
    wave1a)
        run_wave1a
        ;;
    wave1b)
        run_wave1b
        ;;
    wave1)
        [[ "$mode" != "dry-run" ]] && restore_baselines
        run_wave1a
        run_wave1b
        ;;
    wave2)
        run_wave2
        ;;
    wave3)
        run_wave3
        ;;
    all)
        run_preflight
        restore_baselines
        run_wave1a
        run_wave1b
        run_wave2
        run_wave3
        ;;
    analyze)
        run_analyze_all
        ;;
    status)
        run_status
        ;;
    *)
        echo "Usage: $0 {preflight|dry-run|smoke|restore-baselines|wave1a|wave1b|wave1|wave2|wave3|all|analyze|status}" >&2
        exit 2
        ;;
esac
log "Completed mode=$mode"
