#!/usr/bin/env bash
# Use the funded A100 for the frozen method and extend only a passing 3-seed result.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
jq -s -e '.[0].arms==.[1].plan.arms and .[0].seeds==[505,606]' "$d/leftloop/targets_majority3.json" "$w/lf19/targets_majority404/config.json"
while true; do
    win=$(find "$w/reconnectM" -name winner -size +0c -print -quit)
    if [[ -n "$win" ]]; then
        read -r s model < "$win"
        [[ "$model" == A100 ]] || exit 2
        break
    fi
    sleep 5
done
echo "A100 $s"
if [[ $(cat "$w/session") != "$s" ]]; then bash scripts/restore_lf_colab.sh "$s"; fi
retry_majority_cli() {
    for i in 1 2 3; do
        if "$cli" "$@" </dev/null; then return 0; fi
        sleep 6
    done
    return 1
}
launch_majority_phase() {
    local phase=$1
    COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/majority_code.tgz" "$d/leftloop" -C "$w" lf19/targets_majority404
    retry_majority_cli upload -s "$s" "$w/majority_code.tgz" /content/majority_code.tgz
    retry_majority_cli ssh -s "$s" -- bash -c "phase=$phase;"'set -e; cd /content/pac18; folder=lf19/$phase; mkdir -p "$folder"
    if test -s "$folder/pid" && kill -0 "$(cat "$folder/pid")" 2>/dev/null; then echo "Already active";exit 0;fi
    tar -xzf /content/majority_code.tgz
    cp "experiments/reach_dev/leftloop/$phase.json" lf19/plan.json
    nohup env PYTHONPATH=/content/pac18/deps USE_TF=0 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=100 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.boot >> "$folder/job.log" 2>&1 </dev/null &
    echo $! > "$folder/pid"; sleep 2;cat "$folder/pid";tail -3 "$folder/job.log"'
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
    retry_majority_cli ssh -s "$s" -- bash -c "cd /content/pac18 && LF_AUDIT_PHASE=$phase OPENBLAS_NUM_THREADS=1 python3 experiments/reach_dev/leftloop/audit.py"
    retry_majority_cli download -s "$s" /content/pac18/lf_audit.tar.gz "$w/${phase}_audit.tar.gz"
    tar -xzf "$w/${phase}_audit.tar.gz" -C "$w/analysis"
    grep 'DeferredLeft-M' "$w/analysis/$phase/partners.csv"
}
launch_majority_phase targets_majority3
if jq -e '.three | .n==30 and .seeds==[404,505,606] and (.pairs["DeferredLeft-M"] | .det.acc[1]>=-0.03 and .det.rec[0]>0 and .egi.eq[0]>1e-10 and .tlc10.rec[0]>1e-10)' "$w/analysis/targets_majority3/audit.json" ; then
    launch_majority_phase targets_deferred6
else
    echo "Three-seed gate failed. No extension."
fi
