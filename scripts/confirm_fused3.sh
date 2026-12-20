#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
phase=targets_fused3
jq -s -e '.[0].arms == {"DeferredLeft":.[1].DeferredLeft} and .[0].seeds == [505,606]' "$d/leftloop/$phase.json" "$w/analysis/targets_fuse404/promote.json"
while true; do
    win=$(find "$w/reconnect12" -name winner -size +0c -print -quit)
    if [[ -n "$win" ]]; then
        read -r s model < "$win"
        if [[ "$model" == A100 && $(cat "$w/session") == "$s" ]]; then break; fi
    fi
    sleep 4
done
echo "A100 ready $s"
retry_fused_cli() {
    for i in 1 2 3; do
        if "$cli" "$@" </dev/null; then return 0; fi
        sleep 6
    done
    return 1
}
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/fused3_code.tar.gz" "$d/leftloop" -C "$w" lf19/targets_fuse404
retry_fused_cli upload -s "$s" "$w/fused3_code.tar.gz" /content/fused3_code.tar.gz
retry_fused_cli ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; folder=lf19/targets_fused3; mkdir -p "$folder"; if test -s "$folder/pid" && kill -0 "$(cat "$folder/pid")" 2>/dev/null; then echo "Already active";exit 0;fi
tar -xzf /content/fused3_code.tar.gz
cp experiments/reach_dev/leftloop/targets_fused3.json lf19/plan.json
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
        if [[ "$state" == FAILED ]]; then exit 4; fi
    else
        if "$cli" download -s "$s" "/content/pac18/lf19/$phase/job.log" "$w/$phase.log" >/dev/null 2>&1; then
            tail -c 450 "$w/$phase.log"; echo
        else
            status=$("$cli" sessions) || continue
            if [[ "$status" != *"[$s]"* ]]; then echo 'SESSION LOST'; exit 3;fi
        fi
    fi
done
retry_fused_cli ssh -s "$s" -- bash -c 'cd /content/pac18 && LF_AUDIT_PHASE=targets_fused3 OPENBLAS_NUM_THREADS=1 python3 experiments/reach_dev/leftloop/audit.py'
retry_fused_cli download -s "$s" /content/pac18/lf_audit.tar.gz "$w/fused3_audit.tar.gz"
tar -xzf "$w/fused3_audit.tar.gz" -C "$w/analysis"
grep 'DeferredLeft' "$w/analysis/$phase/partners.csv"
