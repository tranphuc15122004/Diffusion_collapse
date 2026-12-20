#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/scoring_session")
n=$1
[[ "$n" =~ ^[0-9]+$ ]]
f=$d/leftloop/adaptive_risk_pick.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
"$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_risk_pick $n"
"$cli" download -s "$s" "/content/pac18/risk_picks$n.tgz" "$w/risk_picks$n.tgz"
tar -xzf "$w/risk_picks$n.tgz" -C "$w/analysis"
for src in "$w/analysis/risk_picks$n/"*;do cp "$src" "$d/lf_research/redc_${n}_$(basename "$src")";done
