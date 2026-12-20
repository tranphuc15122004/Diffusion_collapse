#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/session")
phase=${1:-targets_adaptive1}
[[ "$phase" =~ ^targets_adaptive[0-9]+$ || "$phase" == eos404 || "$phase" == clock404 ]]
retry_adaptive_cli() {
    for i in 1 2 3; do
        if "$cli" "$@" </dev/null; then return 0; fi
        sleep 6
    done
    return 1
}
launch_adaptive_phase() {
    local phase=$1
    local extra=()
    local inputs="$PWD/$w"
    if [[ -s "$w/batches/$phase/plans/$phase.json" ]]; then
        inputs="$PWD/$w/batches/$phase"
        echo "Using frozen validation batch $inputs"
    fi
    if [[ "$phase" != eos404 && "$phase" != clock404 ]]; then extra=(-C "$inputs" "lf19/${phase}_dev" -C "$inputs/plans" "$phase.json"); fi
    COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/$phase.tgz" "$d/leftloop"/adaptive*.py "$d/leftloop/audit.py" ${extra[@]+"${extra[@]}"}
    retry_adaptive_cli upload -s "$s" "$w/$phase.tgz" "/content/$phase.tgz"
    retry_adaptive_cli ssh -s "$s" -- bash -c "phase=$phase;"'set -e; cd /content/pac18; folder=lf19/$phase; mkdir -p "$folder"
    if test -s "$folder/pid" && kill -0 "$(cat "$folder/pid")" 2>/dev/null; then echo "Already active";exit 0;fi
    tar -xzf /content/$phase.tgz
    nohup env PYTHONPATH=/content/pac18/deps HF_HUB_OFFLINE=1 USE_TF=0 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.adaptive_compact "$phase" >> "$folder/job.log" 2>&1 </dev/null &
    echo $! > "$folder/pid";sleep 2;tail -4 "$folder/job.log"'
    while true; do
        sleep 25
        if "$cli" download -s "$s" "/content/pac18/lf19/$phase/snapshot.tar.gz" "$w/$phase.tmp" >/dev/null 2>&1; then
            tar -xzf "$w/$phase.tmp" -C "$w"
            mv "$w/$phase.tmp" "$w/$phase.tar.gz"
            date; cat "$w/lf19/$phase/progress.json"; echo
            state=$(jq -r .state "$w/lf19/$phase/progress.json")
            if [[ "$state" == DONE ]]; then break; fi
            if [[ "$state" == FAILED ]]; then return 4; fi
        elif "$cli" download -s "$s" "/content/pac18/lf19/$phase/job.log" "$w/$phase.log" >/dev/null 2>&1; then
            tail -c 450 "$w/$phase.log"; echo
        else
            status=$("$cli" sessions) || continue
            if [[ "$status" != *"[$s]"* ]]; then echo 'SESSION LOST'; return 3;fi
        fi
    done
    if [[ "$phase" == eos404 || "$phase" == clock404 ]]; then return 0; fi
    retry_adaptive_cli ssh -s "$s" -- bash -c "cd /content/pac18 && LF_AUDIT_PHASE=$phase OPENBLAS_NUM_THREADS=1 python3 experiments/reach_dev/leftloop/audit.py"
    retry_adaptive_cli download -s "$s" /content/pac18/lf_audit.tar.gz "$w/${phase}_audit.tar.gz"
    tar -xzf "$w/${phase}_audit.tar.gz" -C "$w/analysis"
    grep '^three,' "$w/analysis/$phase/partners.csv" || true
}
launch_adaptive_phase "$phase"
