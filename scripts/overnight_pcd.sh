#!/usr/bin/env bash
# B200 DEV-only overnight launcher for PCD v0.2.
# Keeps scripts/overnight_rcd.sh, scripts/overnight_rcd_v2.sh, and old results untouched.
#
# Usage from repo root after `. env_b200.sh`:
#   bash scripts/overnight_pcd.sh          # validate env, lock, detach worker
#   bash scripts/overnight_pcd.sh status   # inspect lock, PID, state.json, status.log
#   bash scripts/overnight_pcd.sh logs     # tail status.log & console.log
#   bash scripts/overnight_pcd.sh package  # build compact results bundle

set -euo pipefail

script=$(readlink -f "$0")
repo_default=$(cd "$(dirname "$script")/.." && pwd)
cd "${REPO_DIR:-$repo_default}"

for req in scripts/run_pcd_b200.py scripts/analyze_pcd.py src/pcd_sampler.py src/pcd_replay.py configs/split_manifest.json; do
    if [[ ! -f "$req" ]]; then
        echo "[PCD_ERROR] Missing required repo file '$req' (cwd=$PWD)." >&2
        exit 2
    fi
done

base="${PCD_BASE_DIR:-$PWD/results/pcd_overnight}"
dev="$base/dev"
smoke="$base/smoke"
logs_dir="$base/logs"
state_file="$base/state.json"
status_log="$base/status.log"
console_log="$base/console.log"
lock_file="$base/lock"
pid_file="$base/pid"
bundle_file="$base/pcd_dev_results_bundle.tar.gz"

py="${PCD_PYTHON:-${VIRTUAL_ENV:-}/bin/python}"
if [[ ! -x "$py" ]]; then
    py=$(command -v python3)
fi

build_results_bundle() {
    mkdir -p "$base"
    local list_file tmp_tgz
    list_file=$(mktemp "$base/.bundle_list.XXXXXX")
    tmp_tgz="${bundle_file}.tmp.$$"
    : > "$list_file"
    for rel in state.json status.log console.log; do
        [[ -f "$base/$rel" ]] && printf '%s\n' "$rel" >> "$list_file"
    done
    if [[ -d "$dev" ]]; then
        (cd "$base" && find dev \( -name "run_meta.json" -o -name "config_manifest.json" -o -name "predictions.jsonl" -o -name "stage2_telemetry.json" -o -name "*_calibration.json" -o -name "*_probe_pool.json" -o -name "*_v_probe.json" -o -name "*_summary.json" -o -name "*_forks.json" -o -name "*_pcd_trace.npz" -o -path "*/item_metrics/*.json" -o -name "*.md" \) | sort) >> "$list_file"
    fi
    tar -czf "$tmp_tgz" -C "$base" -T "$list_file"
    mv "$tmp_tgz" "$bundle_file"
    rm -f "$list_file"
    echo "[PCD_PACKAGE] Built $bundle_file"
}

write_state() {
    local phase="$1"
    local detail="${2:-}"
    mkdir -p "$base"
    "$py" - "$state_file" "$phase" "$detail" <<'PY'
import json, sys, time
from pathlib import Path
p, phase, detail = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
p.write_text(json.dumps({"phase": phase, "detail": detail, "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n")
PY
}

log_status() {
    mkdir -p "$base"
    printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$1" >> "$status_log"
}

run_worker_body() {
    set -euo pipefail
    trap 'ec=$?; write_state "ABORTED_ERROR" "Failed at line $LINENO (exit $ec)"; log_status "[PCD_ABORT] line=$LINENO exit=$ec"; exit $ec' ERR

    log_status "Starting R1 -> R6 pipeline"
    echo "[PCD] Starting R1 -> R6 pipeline at $(date -u +%FT%TZ)"

    write_state "R1_MATH_AUDIT" "Running check_pcd_audit.py and pytest"
    OMP_NUM_THREADS=1 "$py" docs/v3.4.3_sw_vcd_acl2027/check_pcd_audit.py
    OMP_NUM_THREADS=1 "$py" -m pytest -q tests/test_pcd_sampler.py tests/test_pcd_pipeline.py

    write_state "R2_PREFLIGHT_SMOKE" "Running preflight and tiny GPU smoke"
    "$py" scripts/run_pcd_b200.py --stage preflight --out-root "$smoke" --main-python "$py"
    "$py" scripts/run_pcd_b200.py --stage smoke --out-root "$smoke" --main-python "$py"

    write_state "R3_F0_AND_VPROBE" "Running F0 replay, Q_ctrl_pcd calibration, and V_probe"
    "$py" scripts/run_pcd_b200.py --stage f0 --out-root "$dev" --main-python "$py"
    "$py" scripts/run_pcd_b200.py --stage v_probe --out-root "$dev" --main-python "$py"

    write_state "R4_F2_FORKS" "Running F2 coupled forks on CoverageQA DEV"
    "$py" scripts/run_pcd_b200.py --stage f2 --out-root "$dev" --main-python "$py"

    write_state "R5_DEV_MAIN" "Running 116-cell DEV main rollout"
    "$py" scripts/run_pcd_b200.py --stage dev_main --out-root "$dev" --main-python "$py"

    if [[ "${PCD_SKIP_ABLATION:-0}" != "1" ]]; then
        write_state "R5B_DEV_ABLATION" "Running 48-cell DEV ablations"
        "$py" scripts/run_pcd_b200.py --stage dev_ablation --out-root "$dev" --main-python "$py"
    fi

    write_state "R6_ANALYZE" "Running fail-closed PCD analyzer"
    analyze_rc=0
    if [[ "${PCD_SKIP_ABLATION:-0}" != "1" ]]; then
        "$py" scripts/analyze_pcd.py --results-root "$dev" --require-ablations || analyze_rc=$?
    else
        "$py" scripts/analyze_pcd.py --results-root "$dev" || analyze_rc=$?
    fi
    if [[ "$analyze_rc" -ne 0 ]]; then
        write_state "FAILED_OR_INCOMPLETE" "analyze_pcd exited with code $analyze_rc"
        log_status "FAILED_OR_INCOMPLETE analyze_rc=$analyze_rc"
        build_results_bundle
        exit "$analyze_rc"
    fi
    write_state "COMPLETED_DEV_ONLY" "DEV_ONLY_STOP"
    log_status "DEV_ONLY_STOP"
    build_results_bundle
    echo "[PCD] DEV_ONLY_STOP at $(date -u +%FT%TZ)"
}

cmd="${1:-start}"
case "$cmd" in
    status)
        [[ -f "$pid_file" ]] && echo "PID: $(cat "$pid_file")"
        [[ -f "$state_file" ]] && cat "$state_file"
        [[ -f "$status_log" ]] && tail -n 20 "$status_log"
        exit 0
        ;;
    logs)
        [[ -f "$status_log" ]] && { echo "=== status.log ==="; tail -n 40 "$status_log"; }
        [[ -f "$console_log" ]] && { echo "=== console.log ==="; tail -n 60 "$console_log"; }
        exit 0
        ;;
    package)
        build_results_bundle
        exit 0
        ;;
    _worker)
        mkdir -p "$base" "$dev" "$smoke" "$logs_dir"
        exec 9>"$lock_file"
        flock -n 9 || { echo "[PCD_ERROR] Lock held on $lock_file" >&2; exit 2; }
        echo $$ > "$pid_file"
        run_worker_body
        exit 0
        ;;
    start)
        mkdir -p "$base" "$dev" "$smoke" "$logs_dir"
        if ! flock -n "$lock_file" true; then
            echo "[PCD_ERROR] Lock held on $lock_file." >&2
            exit 2
        fi
        if [[ -f "$pid_file" ]]; then
            old_pid=$(cat "$pid_file" || true)
            if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
                echo "[PCD_ERROR] Worker PID $old_pid already running." >&2
                exit 2
            fi
        fi
        nohup bash "$script" _worker >> "$console_log" 2>&1 < /dev/null &
        child_pid=$!
        for _w in $(seq 1 30); do
            if [[ -f "$pid_file" ]] && [[ "$(cat "$pid_file" 2>/dev/null || true)" == "$child_pid" ]]; then
                break
            fi
            if ! kill -0 "$child_pid" 2>/dev/null; then
                echo "[PCD_ERROR] Worker PID $child_pid died immediately on startup (see $console_log)." >&2
                exit 1
            fi
            sleep 0.1
        done
        if [[ ! -f "$pid_file" ]] || ! kill -0 "$child_pid" 2>/dev/null || [[ "$(cat "$pid_file" 2>/dev/null || true)" != "$child_pid" ]]; then
            echo "[PCD_ERROR] Timed out or PID mismatch waiting for worker startup ($pid_file)." >&2
            exit 1
        fi
        echo "[PCD] Launched verified worker PID $child_pid. Monitor with: bash scripts/overnight_pcd.sh status"
        ;;
    *)
        echo "Usage: $0 [start|status|logs|package]" >&2
        exit 2
        ;;
esac
