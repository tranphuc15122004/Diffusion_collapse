#!/usr/bin/env bash
# Observe the actual GPU work, start the next phase and keep local copies.
# Stopping this monitor does not terminate Colab or either experiment.
set -eu -o pipefail
cd "$(dirname "$0")/.."
s="${1:?session required}"
cli="$HOME/bienkieu_env/bin/colab"
dir="$PWD/experiments/reach_dev/colab_runs/llada_continued"
mkdir -p "$dir"
for ((j=0;j<36;j++)); do
    if status=$("$cli" exec -s "$s" -f experiments/reach_dev/status_sweep_colab.py --timeout 90 < /dev/null); then
        printf '%s\n' "$status" | tail -4
        if [[ "$status" == *'"state": "FAILED"'* || "$status" == *Traceback* ]]; then exit 1; fi
        if [[ "$status" == *'"state": "LOADING"'* || "$status" == *'"state": "RUNNING"'* || "$status" == *'RESUME_DONE'* ]]; then
            if [[ "$status" == *'files 416'* && "$status" != *'"state": "LOADING"'* ]]; then
                sleep 18
                continue
            fi
            if bash scripts/queue_llada_round2.sh "$s"; then break; fi
        fi
    fi
    sleep 22
done
if ((j>=36)); then echo 'Check the GPU job and dependencies.'; exit 2; fi
failed=0
audited=0
while true; do
    date
    if bash scripts/snapshot_llada_remote.sh "$s"; then
        failed=0
    else
        failed=$((failed+1))
        if ((failed>=4)); then echo 'Cannot reach runtime'; exit 3; fi
        sleep 30
        continue
    fi
    if grep -Eq '"state": "(FAILED|INCOMPLETE)"' "$dir/sweep18/progress.json"; then exit 4; fi
    if grep -q '"state": "COMPLETE"' "$dir/sweep18/progress.json" && ((audited==0)); then
        if bash scripts/audit_llada_remote.sh "$s"; then audited=1; fi
    fi
    if [[ -f "$dir/round2/progress.json" ]]; then
        if grep -q '"stage": "FAILED"' "$dir/round2/progress.json"; then exit 5; fi
        if grep -q '"stage": "COMPLETE"' "$dir/round2/progress.json" && ((audited==1)); then
            echo "Both experiment stages and audit completed. Keeping $s running."
            exit 0
        fi
    fi
    sleep 240
done
