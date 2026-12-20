#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/scoring_session")
tag=risk_review$1
"$cli" download -s "$s" "/content/pac18/$tag.tgz" "$w/$tag.tgz"
tar -xzf "$w/$tag.tgz" -C "$w/analysis"
for k in "$@";do
    if [[ -f "$w/analysis/$tag/stress$k.csv" ]];then
        mkdir -p "$w/analysis/clock2$k"
        cp "$w/analysis/$tag/stress$k.csv" "$w/analysis/clock2$k/stress.csv"
        cp "$w/analysis/$tag/stress$k.csv" "$d/lf_research/redc_stress$k.csv"
    fi
done
cp "$w/analysis/$tag/summary.csv" "$d/lf_research/redc_summary$1.csv"
cat "$w/analysis/$tag/summary.csv"
