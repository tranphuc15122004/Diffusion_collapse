#!/usr/bin/env bash
# B200 DEV-only overnight launcher for RCD v2 (DEV 0.1).
# Keeps scripts/overnight_rcd.sh and results/rcd_overnight/ completely untouched.
#
# Usage from repo root after `. env_b200.sh`:
#   bash scripts/overnight_rcd_v2.sh          # validate env, lock, detach worker, confirm live start
#   bash scripts/overnight_rcd_v2.sh status   # inspect lock, PID, progress state, and status.log
#   bash scripts/overnight_rcd_v2.sh logs     # view tail of status.log, console.log, and newest job log
#   bash scripts/overnight_rcd_v2.sh package  # build/refresh compact downloadable results bundle

set -euo pipefail

script=$(readlink -f "$0")
repo_default=$(cd "$(dirname "$script")/.." && pwd)
cd "${REPO_DIR:-$repo_default}"

for req in scripts/run_rcd_v2_b200.py scripts/analyze_rcd_v2.py src/rcd_v2_sampler.py src/rcd_v2_replay.py configs/split_manifest.json; do
    if [[ ! -f "$req" ]]; then
        echo "[RCD_V2_ERROR] Missing required repo file '$req' (cwd=$PWD). Run from repo root." >&2
        exit 2
    fi
done

base="${RCD_V2_BASE_DIR:-$PWD/results/rcd_v2_overnight}"
dev="$base/dev"
smoke="$base/smoke"
logs_dir="$base/logs"
state_file="$base/state.json"
status_log="$base/status.log"
console_log="$base/console.log"
lock_file="$base/lock"
pid_file="$base/pid"
bundle_file="$base/rcd_v2_dev_results_bundle.tar.gz"

py="${RCD_V2_PYTHON:-${VIRTUAL_ENV:-}/bin/python}"
audit_py="${RCD_V2_AUDIT_PY:-docs/v3.4.3_sw_vcd_acl2027/check_rcd_v2_audit.py}"
runner_py="${RCD_V2_RUNNER_PY:-scripts/run_rcd_v2_b200.py}"
analyzer_py="${RCD_V2_ANALYZER_PY:-scripts/analyze_rcd_v2.py}"

build_results_bundle() {
    mkdir -p "$base"
    local list_file tmp_tgz
    list_file=$(mktemp "$base/.bundle_list.XXXXXX")
    tmp_tgz="${bundle_file}.tmp.$$"

    : > "$list_file"
    local rel
    for rel in state.json status.log console.log; do
        [[ -f "$base/$rel" ]] && printf '%s\n' "$rel" >> "$list_file"
    done
    if [[ -d "$logs_dir" ]]; then
        (cd "$base" && find logs -maxdepth 2 -type f -name '*.log' | sort) >> "$list_file"
    fi
    [[ -f "$smoke/smoke_summary.json" ]] && printf '%s\n' "smoke/smoke_summary.json" >> "$list_file"
    if [[ -d "$dev" ]]; then
        for rel in dev/RCD_V2_DEV_REPORT.md dev/rcd_v2_dev_summary.json; do
            [[ -f "$base/$rel" ]] && printf '%s\n' "$rel" >> "$list_file"
        done
        if [[ -d "$dev/f0_replay" ]]; then
            (cd "$base" && find dev/f0_replay -maxdepth 1 -type f -name '*.json' | sort) >> "$list_file"
        fi
        if [[ -d "$dev/f2_forks" ]]; then
            (cd "$base" && find dev/f2_forks -maxdepth 1 -type f -name '*.json' | sort) >> "$list_file"
        fi
        if [[ -d "$dev/rollout" ]]; then
            (cd "$base" && find dev/rollout -maxdepth 2 -type f \( \
                -name 'timing_*.json' -o \
                -name 'predictions.jsonl' -o \
                -name 'run_meta.json' -o \
                -name 'config_manifest.json' -o \
                -name 'stage2_telemetry.json' -o \
                -name 'acceptance_summary.json' \
            \) | sort) >> "$list_file"
        fi
    fi

    if [[ ! -s "$list_file" ]]; then
        rm -f "$list_file"
        echo "[RCD_V2_PACKAGE] Nothing to archive yet under $base"
        return 0
    fi

    tar -czf "$tmp_tgz" -C "$base" -T "$list_file"
    mv -f "$tmp_tgz" "$bundle_file"
    rm -f "$list_file"
    echo "[RCD_V2_PACKAGE] Wrote compact bundle: $bundle_file ($(du -h "$bundle_file" | awk '{print $1}'))"
}

cmd="${1:-start}"

if [[ "$cmd" == "status" ]]; then
    mkdir -p "$base"
    if flock -n "$lock_file" true 2>/dev/null; then
        echo "LOCK_STATE: STOPPED (unlocked)"
    else
        echo "LOCK_STATE: RUNNING (LOCK HELD)"
    fi
    if [[ -f "$pid_file" ]]; then
        wpid=$(cat "$pid_file" 2>/dev/null || true)
        if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
            echo "WORKER_PID: $wpid (alive)"
        else
            echo "WORKER_PID: ${wpid:-none} (dead/stale)"
        fi
    else
        echo "WORKER_PID: none"
    fi
    if [[ -f "$state_file" ]]; then
        echo "--- STATE ($state_file) ---"
        if command -v python3 >/dev/null 2>&1; then
            python3 - "$state_file" <<'PY' || cat "$state_file"
import json, sys
s = json.loads(open(sys.argv[1], encoding="utf-8").read())
for k in ("run_id", "worker_pid", "phase", "current_job", "f0_ok", "dev_only", "updated_at", "completed_jobs", "failed_jobs", "blocked_jobs", "last_rc"):
    print(f"  {k}: {s.get(k)}")
PY
        else
            cat "$state_file"
        fi
    fi
    if [[ -f "$status_log" ]]; then
        echo "--- RECENT STATUS ($status_log) ---"
        tail -n 20 "$status_log"
    fi
    exit 0
fi

if [[ "$cmd" == "logs" ]]; then
    if [[ -f "$status_log" ]]; then
        echo "=== $status_log ==="
        tail -n 25 "$status_log"
    fi
    if [[ -f "$console_log" ]]; then
        echo "=== $console_log ==="
        tail -n 25 "$console_log"
    fi
    if [[ -d "$logs_dir" ]]; then
        latest=$(ls -1t "$logs_dir"/*.log 2>/dev/null | head -n 1 || true)
        if [[ -n "$latest" ]]; then
            echo "=== LATEST JOB LOG: $latest ==="
            tail -n 30 "$latest"
        fi
    fi
    exit 0
fi

if [[ "$cmd" == "package" ]]; then
    build_results_bundle
    exit 0
fi

if [[ "$cmd" != "worker" ]]; then
    if [[ "$cmd" != "start" ]]; then
        echo "Usage: bash scripts/overnight_rcd_v2.sh [start|status|logs|package]" >&2
        exit 2
    fi

    if [[ -z "${py}" || ! -x "${py}" ]]; then
        echo "[RCD_V2_ERROR] Active python not found ('$py'). Activate diffu_venv first (e.g. '. env_b200.sh')." >&2
        exit 2
    fi
    for bin_req in timeout setsid flock tar df; do
        command -v "$bin_req" >/dev/null 2>&1 || { echo "[RCD_V2_ERROR] Required command '$bin_req' not found." >&2; exit 2; }
    done

    mkdir -p "$logs_dir" "$dev" "$smoke"
    touch "$base/.write_probe" && rm -f "$base/.write_probe" || { echo "[RCD_V2_ERROR] Directory '$base' not writable." >&2; exit 2; }

    min_kb="${RCD_V2_MIN_KB:-2097152}"
    avail_kb=$(df -Pk "$base" | awk 'NR==2 {print $4}')
    if (( avail_kb < min_kb )); then
        echo "[RCD_V2_ERROR] Insufficient free disk space under $base: ${avail_kb} KB < ${min_kb} KB required." >&2
        exit 2
    fi

    exec 9>"$lock_file"
    flock -n 9 || {
        echo "Already running (lock held on $lock_file). Check with: bash scripts/overnight_rcd_v2.sh status" >&2
        exit 1
    }

    run_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
    export RCD_V2_LOCK_INHERITED=1
    nohup setsid bash "$script" worker "$run_id" </dev/null >>"$console_log" 2>&1 &
    wpid=$!

    ready=0
    for _ in $(seq 1 200); do
        if ! kill -0 "$wpid" 2>/dev/null; then
            break
        fi
        if [[ -f "$state_file" ]] && "$py" - "$state_file" "$run_id" "$wpid" <<'PY' 2>/dev/null
import json, sys
s = json.loads(open(sys.argv[1], encoding="utf-8").read())
sys.exit(0 if (s.get("run_id") == sys.argv[2] and int(s.get("worker_pid", -1)) == int(sys.argv[3])) else 1)
PY
        then
            ready=1
            break
        fi
        sleep 0.05
    done

    # Drop parent's FD 9 duplicate while worker keeps its inherited lock, then verify lock remains held
    exec 9>&-
    unset RCD_V2_LOCK_INHERITED

    if (( ready != 1 )) || ! kill -0 "$wpid" 2>/dev/null || flock -n "$lock_file" true 2>/dev/null; then
        echo "[RCD_V2_ERROR] Background worker failed startup handshake (pid=$wpid, ready=$ready)." >&2
        [[ -f "$console_log" ]] && tail -n 30 "$console_log" >&2 || true
        exit 1
    fi

    echo "========================================================================"
    echo "[RCD_V2_OVERNIGHT_STARTED] run_id=$run_id worker_pid=$wpid"
    echo "Output root : $base"
    echo "DEV root    : $dev"
    echo "State file  : $state_file"
    echo "Status log  : $status_log"
    echo "Console log : $console_log"
    echo "Note        : Worker is LIVE & LOCK HELD; preflight + smoke + DEV pipeline are now running in background."
    echo "              This confirmation means startup succeeded (NOT that smoke already passed). Safe to detach SSH."
    echo "Status cmd  : bash scripts/overnight_rcd_v2.sh status"
    echo "Follow logs : tail -f $status_log"
    echo "Resume cmd  : bash scripts/overnight_rcd_v2.sh"
    echo "========================================================================"
    exit 0
fi

# ======================== BACKGROUND WORKER SECTION ========================
run_id="${2:-$(date -u +%Y%m%dT%H%M%SZ)_worker_$$}"
if [[ "${RCD_V2_LOCK_INHERITED:-0}" != "1" ]]; then
    mkdir -p "$logs_dir" "$dev" "$smoke"
    exec 9>"$lock_file"
    flock -n 9 || { echo "Already running"; exit 1; }
fi

echo $$ > "$pid_file"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

completed_jobs=()
failed_jobs=()
blocked_jobs=()
f0_ok=0
failed=0
analyze_rc=0
phase="STARTING"
current_job="none"
last_rc=0

write_state() {
    local tmp_state="${state_file}.tmp.$$"
    local comp_str="${completed_jobs[*]:-}"
    local fail_str="${failed_jobs[*]:-}"
    local blk_str="${blocked_jobs[*]:-}"
    "$py" - "$tmp_state" "$run_id" "$$" "$phase" "$current_job" "$f0_ok" "$last_rc" "$comp_str" "$fail_str" "$blk_str" "$base" "$dev" <<'PY'
import datetime, json, sys
tmp_p, run_id, wpid, phase, cur, f0_ok, rc, c_str, f_str, b_str, base_p, dev_p = sys.argv[1:13]
payload = {
    "run_id": run_id,
    "worker_pid": int(wpid),
    "phase": phase,
    "current_job": cur,
    "f0_ok": bool(int(f0_ok)),
    "dev_only": True,
    "last_rc": int(rc),
    "base_dir": base_p,
    "dev_dir": dev_p,
    "completed_jobs": [x for x in c_str.split() if x],
    "failed_jobs": [x for x in f_str.split() if x],
    "blocked_jobs": [x for x in b_str.split() if x],
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
open(tmp_p, "w", encoding="utf-8").write(json.dumps(payload, indent=2) + "\n")
PY
    mv -f "$tmp_state" "$state_file"
}

log_status() {
    echo "$(date -Is) $*" | tee -a "$status_log"
}

on_worker_exit() {
    local rc=$?
    last_rc=$rc
    if [[ "$phase" != "DEV_COMPLETED" && "$phase" != "FAILED_OR_INCOMPLETE" && "$phase" != "ABORTED_PREFLIGHT" && "$phase" != "ABORTED_SMOKE" ]]; then
        phase="INTERRUPTED_OR_EXITED"
        write_state || true
    fi
    log_status "EXIT worker rc=$rc phase=$phase"
}
trap on_worker_exit EXIT

write_state
log_status "WORKER_START run_id=$run_id pid=$$ base=$base py=$py"

retry_sleep="${RCD_V2_RETRY_SLEEP:-30}"

# Close FD 9 in child jobs so subprocesses never retain the exclusive lock on exit.
run_job() {
    local name=$1
    local kind=$2
    shift 2
    current_job="$name"
    write_state
    local attempt rc limit
    if [[ "$kind" == "smoke" ]]; then
        limit="${RCD_V2_SMOKE_TIMEOUT:-45m}"
    else
        limit="${RCD_V2_JOB_TIMEOUT:-0}"
    fi

    for attempt in 1 2; do
        log_status "START $name attempt=$attempt limit=$limit"
        set +e
        timeout -k 90s "$limit" "$@" 9>&- 2>&1 | tee -a "$logs_dir/${name}.log" 9>&-
        rc=${PIPESTATUS[0]}
        set -e
        last_rc=$rc
        if (( rc == 0 )); then
            completed_jobs+=("$name")
            current_job="none"
            write_state
            log_status "DONE $name"
            return 0
        fi
        if (( attempt == 1 )); then
            log_status "RETRY $name rc=$rc sleep=${retry_sleep}s"
            sleep "$retry_sleep"
        fi
    done

    failed_jobs+=("$name")
    failed=1
    current_job="none"
    write_state
    log_status "FAILED $name rc=$rc"
    return 1
}

# 1. Preflight + mathematical audit (fatal before any GPU allocation)
phase="PREFLIGHT"
write_state
if ! run_job preflight_math_audit smoke "$py" "$audit_py"; then
    phase="ABORTED_PREFLIGHT"
    write_state
    exit 1
fi
if ! run_job preflight_env smoke "$py" -u "$runner_py" --stage preflight --main-python "$py"; then
    phase="ABORTED_PREFLIGHT"
    write_state
    exit 1
fi

# 2. Isolated Smoke Gate (fatal before heavy DEV run)
phase="SMOKE"
write_state
if ! run_job smoke smoke "$py" -u "$runner_py" --stage smoke_check --main-python "$py" --out-root "$smoke" --batch-size-qa 8 --batch-size-open 8; then
    phase="ABORTED_SMOKE"
    write_state
    exit 1
fi

# 3. Production F0 Replay + per-model x task Q_ctrl recalibration
phase="F0_REPLAY"
write_state
if run_job f0 long "$py" -u "$runner_py" --stage f0 --main-python "$py" --out-root "$dev" --split pilot --seeds 101 --k-draws 2 --skip-if-valid; then
    f0_ok=1
else
    f0_ok=0
fi
write_state

# 4. Production F2 Coupled Continuation Forks (CoverageQA DEV seed 303, K=8; run per model for error isolation)
phase="F2_FORKS"
write_state
for fam in dream llada; do
    run_job "f2_${fam}" long "$py" -u "$runner_py" --stage f2 --main-python "$py" --out-root "$dev" --split pilot --models "$fam" --seeds 303 --k-draws 8 --skip-if-valid || true
done

# 5. Production DEV Main Rollout (88 cells = 40 + 16 + 24 + 8)
phase="ROLLOUT_MAIN"
write_state
run_job dev_core long "$py" -u "$runner_py" --stage dev_core --main-python "$py" --out-root "$dev" --workers 1 --retries 1 --batch-size-qa 8 --batch-size-open 8 || true
run_job dev_short long "$py" -u "$runner_py" --stage dev_short --main-python "$py" --out-root "$dev" --workers 1 --retries 1 --batch-size-qa 8 --batch-size-open 8 || true
run_job dev_controls_base long "$py" -u "$runner_py" --stage dev_controls_base --main-python "$py" --out-root "$dev" --workers 1 --retries 1 --batch-size-qa 8 --batch-size-open 8 || true

if (( f0_ok == 1 )); then
    run_job dev_qctrl long "$py" -u "$runner_py" --stage dev_qctrl --main-python "$py" --out-root "$dev" --workers 1 --retries 1 --batch-size-qa 8 --batch-size-open 8 || true
else
    blocked_jobs+=("dev_qctrl")
    failed=1
    write_state
    log_status "BLOCKED dev_qctrl (depends on F0 Q_ctrl calibration which failed)"
fi

# 6. Primary A/B/C Report BEFORE Ablations
phase="ANALYZE_MAIN"
write_state
run_job analyze_main long "$py" -u "$analyzer_py" --results-root "$dev" --allow-incomplete || true

# 7. Priority Ablations (up to 48 cells), updating report after each group
if [[ "${RCD_V2_SKIP_ABLATIONS:-0}" != "1" ]]; then
    phase="ROLLOUT_ABLATION"
    write_state
    for ab_stage in ablation_signal ablation_timing ablation_2x2; do
        run_job "$ab_stage" long "$py" -u "$runner_py" --stage "$ab_stage" --main-python "$py" --out-root "$dev" --workers 1 --retries 1 --batch-size-qa 8 --batch-size-open 8 || true
        run_job "analyze_${ab_stage}" long "$py" -u "$analyzer_py" --results-root "$dev" --allow-incomplete || true
    done
fi

# 8. Final Fail-Closed Audit (NO --allow-incomplete -> non-zero on missing/INCOMPLETE/uncertified/leakage)
phase="ANALYZE_FINAL"
write_state
set +e
"$py" -u "$analyzer_py" --results-root "$dev" 9>&- 2>&1 | tee -a "$logs_dir/analyze_final.log" 9>&-
analyze_rc=${PIPESTATUS[0]}
set -e
last_rc=$analyze_rc
if (( analyze_rc == 0 )); then
    completed_jobs+=("analyze_final")
else
    failed_jobs+=("analyze_final")
    failed=1
fi

# 9. Package compact downloadable DEV results bundle
phase="PACKAGE"
write_state
build_results_bundle 9>&- 2>&1 | tee -a "$logs_dir/package.log" || true

# Strictly stop at DEV (never trigger val_unseen, F3, frozen_eta, or Phase C).
if (( failed != 0 || analyze_rc != 0 )); then
    phase="FAILED_OR_INCOMPLETE"
    write_state
    log_status "DEV_ONLY_STOP status=FAILED_OR_INCOMPLETE analyze_rc=$analyze_rc failed=$failed"
    exit 1
fi

phase="DEV_COMPLETED"
last_rc=0
write_state
log_status "DEV_ONLY_STOP status=DEV_COMPLETED bundle=$bundle_file"
exit 0
