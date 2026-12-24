#!/usr/bin/env bash
# Orchestrator for the 3-priority Phase C experimental expansion.
# Usage:
#   bash scripts/run_phase_c_expansion.sh {dry-run|wave1a|wave1b|wave1|wave2|wave3|all}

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
    elif [[ -x "$repo_root/.venv_3090/bin/python" ]]; then
        echo "$repo_root/.venv_3090/bin/python"
    else
        command -v python3 || command -v python
    fi
}

PY="$(resolve_python)"
CONFIG="configs/official_baselines_b200.yaml"
OUT_BASE="${OUT_BASE:-$repo_root/results/official_baselines_b200}"
ROLLOUT_GPU="${ROLLOUT_GPU:-0}"
ANALYZE_GPU="${ANALYZE_GPU:-1}"
DRY_FLAG=()
[[ "$mode" == "dry-run" ]] && DRY_FLAG=(--dry-run)

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

log() {
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [PHASE_C_EXP] $*"
}

check_free_disk_gb() {
    local min_gb="$1"
    local label="$2"
    local avail_gb
    avail_gb=$(df -BG --output=avail "$repo_root" | tail -n 1 | tr -dc '0-9')
    if [[ "$mode" == "dry-run" ]]; then
        log "Disk check ($label): avail=${avail_gb}G (required>=${min_gb}G on live run)"
        return 0
    fi
    if [[ "${avail_gb:-0}" -lt "$min_gb" ]]; then
        log "ERROR: Insufficient free disk for $label: avail=${avail_gb}G < required=${min_gb}G" >&2
        exit 2
    fi
    log "Disk check OK ($label): avail=${avail_gb}G >= ${min_gb}G"
}

is_hf_cached() {
    local repo_dir_name="$1"
    local rev="$2"
    local hf_hub="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
    [[ -d "$hf_hub/models--${repo_dir_name}/snapshots/${rev}" ]]
}

set_offline_if_cached() {
    local all_cached=1
    while [[ $# -ge 2 ]]; do
        if ! is_hf_cached "$1" "$2"; then
            all_cached=0
        fi
        shift 2
    done
    if [[ "$all_cached" -eq 1 ]]; then
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
    else
        unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true
    fi
}

run_analyze_and_package() {
    local out_dir="$1"
    [[ "$mode" == "dry-run" ]] && return 0
    log "Analyzing (BGE-M3 on GPU $ANALYZE_GPU): $out_dir"
    CUDA_VISIBLE_DEVICES="$ANALYZE_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$PY" scripts/analyze_official_baselines.py \
        --results-dir "$out_dir" --split-mode phase_c --k 8 --device cuda
    log "Packaging bundle: $out_dir"
    OUT_ROOT="$out_dir" PYTHON_EXE="$PY" \
        bash scripts/run_official_baselines_b200.sh package
}

run_wave1a() {
    local out_dir="$OUT_BASE/phase_c"
    log "=== Wave 1A: Instruct proposed arms (T=0.6, 48 jobs, 0 GB extra disk) ==="
    set_offline_if_cached \
        "Dream-org--Dream-v0-Instruct-7B" "05334cb9faaf763692dcf9d8737c642be2b2a6ae" \
        "GSAI-ML--LLaDA-8B-Instruct" "08b83a6feb34df1a6011b80c3c00c7563e963b07"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset baselines_phase_c \
        --models dream,llada \
        --arms m3_rac318,rcd05,lfstart2,lf_hnr \
        --allow-proposed-on-phase-c \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_dir" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    run_analyze_and_package "$out_dir"
}

run_wave1b() {
    local out_dir="$OUT_BASE/phase_c"
    log "=== Wave 1B: Twin AR Qwen2.5-7B-Instruct (T=0.6, 6 jobs) ==="
    if ! is_hf_cached "Qwen--Qwen2.5-7B-Instruct" "a09a35458c702b33eeacc393d103063234e8bc28"; then
        check_free_disk_gb 18 "Qwen2.5-7B-Instruct"
    fi
    set_offline_if_cached "Qwen--Qwen2.5-7B-Instruct" "a09a35458c702b33eeacc393d103063234e8bc28"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset phase_c_ar_ref \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_dir" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    run_analyze_and_package "$out_dir"
}

run_wave2() {
    local out_dir="$OUT_BASE/phase_c_t10"
    log "=== Wave 2: Instruct T=1.0 expansion (96 diff + 6 AR = 102 jobs) ==="
    set_offline_if_cached \
        "Dream-org--Dream-v0-Instruct-7B" "05334cb9faaf763692dcf9d8737c642be2b2a6ae" \
        "GSAI-ML--LLaDA-8B-Instruct" "08b83a6feb34df1a6011b80c3c00c7563e963b07"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset baselines_phase_c_t10 \
        --arms official_tlc,egi_paper,official_taps,official_eoser,b0_det,m3_rac318,rcd05,lf_hnr \
        --allow-proposed-on-phase-c \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_dir" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    if ! is_hf_cached "Qwen--Qwen2.5-7B-Instruct" "a09a35458c702b33eeacc393d103063234e8bc28"; then
        check_free_disk_gb 18 "Qwen2.5-7B-Instruct (T=1.0)"
    fi
    set_offline_if_cached "Qwen--Qwen2.5-7B-Instruct" "a09a35458c702b33eeacc393d103063234e8bc28"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset phase_c_ar_ref \
        --temperature 1.0 \
        --rank-temperature 1.0 \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_dir" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    run_analyze_and_package "$out_dir"
}

run_wave3() {
    local out_t06="$OUT_BASE/phase_c_base"
    local out_t10="$OUT_BASE/phase_c_base_t10"
    log "=== Wave 3: Base models on CoverageQA test_unseen (unified_fewshot, T=0.6 & T=1.0, 68 jobs) ==="
    if ! is_hf_cached "Dream-org--Dream-v0-Base-7B" "6572adb5535263e4d1a337b56942ba48b6dee2a9" \
       || ! is_hf_cached "GSAI-ML--LLaDA-8B-Base" "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"; then
        check_free_disk_gb 32 "Dream-v0-Base-7B + LLaDA-8B-Base"
    fi
    set_offline_if_cached \
        "Dream-org--Dream-v0-Base-7B" "6572adb5535263e4d1a337b56942ba48b6dee2a9" \
        "GSAI-ML--LLaDA-8B-Base" "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"

    # T=0.6 diffusion base
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset baselines_phase_c_base_covqa \
        --arms official_tlc,egi_paper,official_taps,official_eoser,b0_det,m3_rac318,rcd05,lf_hnr \
        --allow-proposed-on-phase-c \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_t06" \
        --python "$PY" \
        "${DRY_FLAG[@]}"

    if ! is_hf_cached "Qwen--Qwen2.5-7B" "d149729398750b98c0af14eb82c78cfe92750796"; then
        check_free_disk_gb 18 "Qwen2.5-7B"
    fi
    set_offline_if_cached "Qwen--Qwen2.5-7B" "d149729398750b98c0af14eb82c78cfe92750796"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset phase_c_base_ar_covqa \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_t06" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    run_analyze_and_package "$out_t06"

    # T=1.0 diffusion base + AR base
    set_offline_if_cached \
        "Dream-org--Dream-v0-Base-7B" "6572adb5535263e4d1a337b56942ba48b6dee2a9" \
        "GSAI-ML--LLaDA-8B-Base" "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset baselines_phase_c_base_covqa \
        --arms official_tlc,egi_paper,official_taps,official_eoser,b0_det,m3_rac318,rcd05,lf_hnr \
        --allow-proposed-on-phase-c \
        --temperature 1.0 \
        --rank-temperature 1.0 \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_t10" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    set_offline_if_cached "Qwen--Qwen2.5-7B" "d149729398750b98c0af14eb82c78cfe92750796"
    "$PY" scripts/run_official_baselines_b200.py \
        --config "$CONFIG" \
        --preset phase_c_base_ar_covqa \
        --temperature 1.0 \
        --rank-temperature 1.0 \
        --gpus "$ROLLOUT_GPU" \
        --out-root "$out_t10" \
        --python "$PY" \
        "${DRY_FLAG[@]}"
    run_analyze_and_package "$out_t10"
}

case "$mode" in
    dry-run)
        run_wave1a
        run_wave1b
        run_wave2
        run_wave3
        ;;
    wave1a)
        run_wave1a
        ;;
    wave1b)
        run_wave1b
        ;;
    wave1)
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
        run_wave1a
        run_wave1b
        run_wave2
        run_wave3
        ;;
    *)
        echo "Usage: $0 {dry-run|wave1a|wave1b|wave1|wave2|wave3|all}" >&2
        exit 2
        ;;
esac
log "Completed mode=$mode"
