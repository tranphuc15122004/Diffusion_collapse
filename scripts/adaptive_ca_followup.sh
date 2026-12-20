#!/usr/bin/env bash
# Archive the sweep as 138..141 so it never overwrites the top-22 stress files.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
for k in 38 39 40 41;do
    mkdir -p "$w/analysis/clock1$k"
    cp "$d/lf_research/ca_sweep38_stress$k.csv" "$w/analysis/clock1$k/stress.csv"
done
choices=$(cat "$d/lf_research/ca11_choices.json")
while [[ "$(jq -r .state "$w/lf19/targets_adaptive10/progress.json")" != DONE ]];do
    if [[ "$(jq -r .state "$w/lf19/targets_adaptive10/progress.json")" == FAILED ]];then exit 1;fi
    sleep 8
done
bash scripts/adaptive_ca_transfer.sh 138 139 140 141
bash scripts/adaptive_ca_confirm.sh 11 "$choices"
bash scripts/adaptive_ca_summary.sh 11
