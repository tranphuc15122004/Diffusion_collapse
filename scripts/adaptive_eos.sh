#!/usr/bin/env bash
# Screen the EOS crossing bank, or lock a JSON mapping of names to 404 survivors.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
module=experiments.reach_dev.leftloop.adaptive_eos_screen
jq -e '.state=="DONE" and .n==300' "$w/lf19/eos404/progress.json"
"$cli" upload -s "$s" "$d/leftloop/adaptive_eos_screen.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_eos_screen.py
"$cli" upload -s "$s" "$d/leftloop/adaptive_records.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_records.py
if [[ $# = 0 ]]; then
    "$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -u -m $module"
    "$cli" download -s "$s" /content/pac18/eos_screen.tgz "$w/eos_screen.tgz"
    tar -xzf "$w/eos_screen.tgz" -C "$w/analysis"
    "$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -u -m $module records"
    "$cli" download -s "$s" /content/pac18/eos_records.tgz "$w/eos_records.tgz"
    tar -xzf "$w/eos_records.tgz" -C "$w/analysis"
else
    phase=$1
    [[ "$phase" =~ ^targets_adaptive[0-9]+$ ]]
    echo "$2" | jq -e 'type=="object" and length>0 and all(to_entries[];(.key |test("^[A-Za-z0-9_-]+$")) and (.value|type=="number"))'
    choices=$(echo "$2"|jq -c .)
    "$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m $module $phase '$choices'"
    "$cli" download -s "$s" "/content/pac18/${phase}_lock.tgz" "$w/${phase}_lock.tgz"
    tar -xzf "$w/${phase}_lock.tgz" -C "$w"
fi
