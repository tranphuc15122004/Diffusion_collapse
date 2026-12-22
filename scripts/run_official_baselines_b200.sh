#!/usr/bin/env bash
# Offline B200 launcher for YAML-configured official upstream baselines.
#
# Phase C Policy:
#   - External official baselines & neutral references run on `phase_c` out of the box.
#   - Proposed methods (m3_rac318, rcd05, rcd_v2) stay locked to DEV/VAL unless
#     ALLOW_PROPOSED_ON_PHASE_C=1 is explicitly set.
#
# Usage from repo root after `. env_b200.sh`:
#   bash scripts/run_official_baselines_b200.sh list      # show all presets, splits, and arms
#   bash scripts/run_official_baselines_b200.sh dry-run   # print planned jobs
#   bash scripts/run_official_baselines_b200.sh smoke     # fast 2-item verification
#   bash scripts/run_official_baselines_b200.sh run       # launch detached worker
#   bash scripts/run_official_baselines_b200.sh status    # inspect PID, progress, and tail
#   bash scripts/run_official_baselines_b200.sh logs      # tail status/console/latest job log
#   bash scripts/run_official_baselines_b200.sh analyze   # score outputs (per-split if multi-split)
#   bash scripts/run_official_baselines_b200.sh package   # archive compact results tarball

set -euo pipefail

mode="${1:-run}"
script=$(readlink -f "$0")
repo_default=$(cd "$(dirname "$script")/.." && pwd)
cd "${REPO_DIR:-$repo_default}"

config="${CONFIG:-configs/official_baselines_b200.yaml}"
preset="${PRESET:-baselines_phase_c}"
split_mode="${SPLIT_MODE:-}"
gpus="${GPUS:-0}"
models="${MODELS:-}"
arms="${ARMS:-}"
datasets="${DATASETS:-}"
seeds="${SEEDS:-}"
models_dir="${B200_MODELS_DIR:-/workspace/storage-shared/nlp/users/phuctd8/models}"
ref_dir="${REF_DIR:-}"
allow_proposed="${ALLOW_PROPOSED_ON_PHASE_C:-0}"
batch_size_qa="${BATCH_SIZE_QA:-}"
batch_size_open="${BATCH_SIZE_OPEN:-}"

py="${PYTHON_EXE:-}"
if [[ -z "$py" && -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    py="${VIRTUAL_ENV}/bin/python"
fi
if [[ -z "$py" ]]; then
    py=$(command -v python3 || command -v python)
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

if [[ ! -f "third_party/MANIFEST.json" ]]; then
    echo "[OFFICIAL_ERROR] Missing third_party/MANIFEST.json (cwd=$PWD)." >&2
    exit 2
fi
if [[ ! -f "$config" ]]; then
    echo "[OFFICIAL_ERROR] Missing config file '$config' (cwd=$PWD)." >&2
    exit 2
fi

if [[ -n "${OUT_ROOT:-}" ]]; then
    out_root="$OUT_ROOT"
elif [[ "$split_mode" == "all" || "$preset" == "baselines_all_splits" ]]; then
    out_root="$PWD/results/official_baselines_b200"
elif [[ -n "$split_mode" ]]; then
    out_root="$PWD/results/official_baselines_b200/$split_mode"
elif [[ "$preset" == *"dev"* ]]; then
    out_root="$PWD/results/official_baselines_b200/dev"
elif [[ "$preset" == *"val"* ]]; then
    out_root="$PWD/results/official_baselines_b200/val"
else
    out_root="$PWD/results/official_baselines_b200/phase_c"
fi

build_args=(--config "$config" --preset "$preset" --models-dir "$models_dir" --gpus "$gpus" --out-root "$out_root" --python "$py")
[[ -n "$split_mode" ]] && build_args+=(--split-mode "$split_mode")
[[ -n "$models" ]] && build_args+=(--models "$models")
[[ -n "$arms" ]] && build_args+=(--arms "$arms")
[[ -n "$datasets" ]] && build_args+=(--datasets "$datasets")
[[ -n "$seeds" ]] && build_args+=(--seeds "$seeds")
[[ -n "$batch_size_qa" ]] && build_args+=(--batch-size-qa "$batch_size_qa")
[[ -n "$batch_size_open" ]] && build_args+=(--batch-size-open "$batch_size_open")
[[ "$allow_proposed" == "1" ]] && build_args+=(--allow-proposed-on-phase-c)

pid_file="$out_root/pid"
console_log="$out_root/console.log"
status_log="$out_root/status.log"
tag="$(basename "$out_root")"
bundle_file="$out_root/official_baselines_${tag}_bundle.tar.gz"

run_analyze() {
    local ran_any=0
    if [[ -d "$out_root/rollout" ]]; then
        local sp="${split_mode:-phase_c}"
        [[ "$out_root" == */dev ]] && sp="dev"
        [[ "$out_root" == */val ]] && sp="val"
        local an_args=(--results-dir "$out_root" --split-mode "$sp")
        [[ -n "$ref_dir" ]] && an_args+=(--ref-dir "$ref_dir")
        "$py" scripts/analyze_official_baselines.py "${an_args[@]}"
        ran_any=1
    else
        for sp in dev val phase_c; do
            if [[ -d "$out_root/$sp/rollout" ]]; then
                local an_args=(--results-dir "$out_root/$sp" --split-mode "$sp")
                [[ -n "$ref_dir" && "$sp" == "dev" ]] && an_args+=(--ref-dir "$ref_dir")
                "$py" scripts/analyze_official_baselines.py "${an_args[@]}"
                ran_any=1
            fi
        done
    fi
    if [[ "$ran_any" -eq 0 ]]; then
        echo "[OFFICIAL_ERROR] No rollout directories found under $out_root" >&2
        return 1
    fi
}

case "$mode" in
    list)
        exec "$py" scripts/run_official_baselines_b200.py --config "$config" --list-configs
        ;;
    dry-run)
        exec "$py" scripts/run_official_baselines_b200.py "${build_args[@]}" --dry-run
        ;;
    smoke)
        exec "$py" scripts/run_official_baselines_b200.py "${build_args[@]}" --smoke
        ;;
    run)
        mkdir -p "$out_root"
        if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
            echo "[OFFICIAL_BASELINES] Already running with PID $(cat "$pid_file"). Use 'status' or 'logs'." >&2
            exit 1
        fi
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) LAUNCH preset=$preset split_mode=${split_mode:-preset} gpus=$gpus out_root=$out_root" | tee -a "$status_log"
        nohup bash -c '
            set -euo pipefail
            "'"$py"'" scripts/run_official_baselines_b200.py "$@"
            rc=$?
            echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) RUN_DONE rc=$rc" >> "'"$status_log"'"
            if [[ $rc -eq 0 ]]; then
                OUT_ROOT="'"$out_root"'" SPLIT_MODE="'"$split_mode"'" REF_DIR="'"$ref_dir"'" PYTHON_EXE="'"$py"'" CONFIG="'"$config"'" PRESET="'"$preset"'" \
                    bash "'"$script"'" analyze >> "'"$status_log"'" 2>&1 || true
            fi
        ' _ "${build_args[@]}" > "$console_log" 2>&1 < /dev/null &
        echo $! > "$pid_file"
        sleep 2
        if kill -0 "$(cat "$pid_file")" 2>/dev/null; then
            echo "[OFFICIAL_BASELINES] Detached PID $(cat "$pid_file") | logs: $console_log"
        else
            echo "[OFFICIAL_BASELINES] Worker exited immediately; check $console_log" >&2
            tail -n 30 "$console_log" >&2 || true
            exit 1
        fi
        ;;
    status)
        if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
            echo "PID: $(cat "$pid_file") (RUNNING)"
        else
            echo "PID: not running"
        fi
        [[ -f "$status_log" ]] && tail -n 10 "$status_log"
        [[ -f "$console_log" ]] && tail -n 15 "$console_log"
        ;;
    logs)
        [[ -f "$status_log" ]] && { echo "=== status.log ==="; tail -n 20 "$status_log"; }
        [[ -f "$console_log" ]] && { echo "=== console.log ==="; tail -n 40 "$console_log"; }
        newest=$(find "$out_root" -path '*/logs/*.log' -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2- || true)
        [[ -n "$newest" ]] && { echo "=== $newest ==="; tail -n 40 "$newest"; }
        ;;
    analyze)
        run_analyze
        ;;
    package)
        mkdir -p "$out_root"
        files=()
        for f in manifest.json run_status.json status.log console.log OFFICIAL_BASELINES_REPORT.md official_baselines_summary.json; do
            [[ -f "$out_root/$f" ]] && files+=("$f")
        done
        for d in logs dev val phase_c; do
            if [[ -d "$out_root/$d" ]]; then
                while IFS= read -r rel; do files+=("$rel"); done < <(
                    cd "$out_root" && find "$d" -maxdepth 3 -type f \( -name 'run_meta.json' -o -name 'predictions.jsonl' -o -name 'config_manifest.json' -o -name '*.log' -o -name 'OFFICIAL_BASELINES_REPORT.md' -o -name 'official_baselines_summary.json' \) | sort
                )
            fi
        done
        if [[ -d "$out_root/rollout" ]]; then
            while IFS= read -r rel; do files+=("$rel"); done < <(
                cd "$out_root" && find rollout -maxdepth 2 -type f \( -name 'run_meta.json' -o -name 'predictions.jsonl' -o -name 'config_manifest.json' \) | sort
            )
        fi
        tar -czf "$bundle_file" -C "$out_root" "${files[@]}"
        ls -lh "$bundle_file"
        ;;
    *)
        echo "Usage: $0 {list|dry-run|smoke|run|status|logs|analyze|package}" >&2
        exit 2
        ;;
esac
