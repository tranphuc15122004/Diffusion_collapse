#!/usr/bin/env bash
# From the repo root in the activated venv: bash scripts/overnight_rcd.sh
set -euo pipefail
script=$(readlink -f "$0")
cd "${REPO_DIR:-$PWD}"
test -f scripts/run_stage2f_b200.py || { echo "Run from repo root"; exit 2; }
base="$PWD/results/rcd_overnight"
mkdir -p "$base/logs"
if [[ ${1:-} == status ]]; then
    if flock -n "$base/lock" true; then echo "STOPPED"; else echo "LOCK HELD"; fi
    tail -12 "$base/status.log" || :
    exit 0
fi
if [[ ${1:-} != worker ]]; then
    test -x "${VIRTUAL_ENV:?Activate diffu_venv}/bin/python"
    command -v timeout >/dev/null
    command -v setsid >/dev/null
    command -v flock >/dev/null
    exec 9>"$base/lock"
    flock -n 9 || { echo "Already running"; exit 1; }
    nohup setsid bash "$script" worker </dev/null >>"$base/console.log" 2>&1 &
    echo "Started. Follow with tail -f $base/console.log"
    exit
fi
echo $$ > "$base/pid"
trap 'rc=$?; echo "$(date -Is) EXIT $rc" | tee -a "$base/status.log"' EXIT
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py="${VIRTUAL_ENV:?Activate diffu_venv}/bin/python"
runner=("$py" -u scripts/run_stage2f_b200.py --main-python "$py" --workers 1 --batch-size-qa 8 --batch-size-open 8)
dev="$base/dev"
failed=0
job() {
    local name=$1
    shift
    if [[ $name != preflight && $name != analyze_* && -f "$base/$name.ok" ]]; then
        echo "SKIP $name"
        return 0
    fi
    local attempt rc limit=${RCD_JOB_TIMEOUT:-0}
    [[ $name == smoke* || $name == preflight ]] && limit=${RCD_SMOKE_TIMEOUT:-45m}
    for attempt in 1 2; do
        echo "$(date -Is) START $name attempt=$attempt limit=$limit" | tee -a "$base/status.log"
        if timeout -k 90s "$limit" "$@" 2>&1 | tee -a "$base/logs/$name.log"; then
            touch "$base/$name.ok" || exit 1
            echo "$(date -Is) DONE $name" | tee -a "$base/status.log"
            return 0
        else
            rc=$?
        fi
        if (( attempt == 1 )); then
            echo "$(date -Is) RETRY $name rc=$rc" | tee -a "$base/status.log"
            sleep 30
        fi
    done
    echo "$(date -Is) FAILED $name rc=$rc" | tee -a "$base/status.log"
    failed=1
    return 1
}
run() { local name=$1 root=$2 stage=$3; shift 3; job "$name" "${runner[@]}" --stage "$stage" --out-root "$root" "$@"; }
job preflight "${runner[@]}" --stage f1a --preflight
"$py" -c 'import torch, transformers; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and transformers.__version__=="4.57.6"'
sm="$base/smoke"
if run smoke0 "$sm" f0 --max-items 1 --k-draws 1; then
    run f0 "$dev" f0 --f0-split pilot --seeds 101 --k-draws 2 || :
fi
for s in f1a f1b f1c; do
    if run smoke_$s "$sm" "$s" --max-items 1; then
        run "$s" "$dev" "$s" || :
    fi
done
if [[ -f "$base/f0.ok" ]]; then
    for e in 02 05; do
        d="$base/control_$e"
        mkdir -p "$d"
        ln -sfnT "$dev/f0_replay" "$d/f0_replay"
        run "f1d_$e" "$d" f1d --rcd-eta "0.$e" || :
    done
fi
analyze() {
    local name=$1 root=$2
    job "analyze_$name" "$py" -u scripts/analyze_stage2f.py --results-root "$root" || :
}
analyze screen "$dev"
for e in 02 05; do
    d="$base/control_$e"
    if [[ -f "$base/f1d_$e.ok" ]]; then
        for path in "$dev"/f1/*_s101; do
            [[ -d "$path" ]] && ln -sfnT "$path" "$d/f1/${path##*/}"
        done
        analyze "control_$e" "$d"
    fi
done
for mode in fixed 02 05; do
    flags=()
    if [[ $mode != fixed ]]; then flags=(--policy-forks --rcd-eta "0.$mode"); fi
    for m in dream llada; do
        opts=(--models "$m" --datasets coverageqa --seeds 303 "${flags[@]}")
        if run "smoke2_${mode}_$m" "$sm" f2 --max-items 1 --k-draws 2 "${opts[@]}"; then
            run "f2_${mode}_$m" "$dev" f2 --k-draws 8 "${opts[@]}" || :
        fi
    done
done
analyze dev "$dev"
# Require the externally frozen pilot decision. Never select eta on validation outcomes.
if (( failed )); then echo "Check failed jobs in $base/status.log and relaunch"; exit 1; fi
if [[ ! -s "$base/frozen_eta" ]]; then
    echo "DEV COMPLETE. Stopped before F3. Set frozen_eta (0.02 or 0.05). Relaunch after selection." | tee -a "$base/status.log"
    exit 0
fi
eta=$(cat "$base/frozen_eta")
[[ $eta == 0.02 || $eta == 0.05 ]] || exit 2
d="$base/validation_$eta"
mkdir -p "$d"
ln -sfnT "$dev/f0_replay" "$d/f0_replay"
run "f3_$eta" "$d" f3_primary --rcd-eta "$eta"
run "controls_$eta" "$d" f3_primary --rcd-eta "$eta" --arms a2_cp15_risk18,q_ctrl --datasets coverageqa,infinity_chat100
run "low_nfe_$eta" "$d" f3_low_nfe --rcd-eta "$eta"
analyze validation "$d"
exit "$failed"
