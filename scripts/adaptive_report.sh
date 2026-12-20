#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
"$cli" upload -s "$s" "$d/leftloop/adaptive_report.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_report.py
"$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_report"
"$cli" download -s "$s" /content/pac18/adaptive_report.tgz "$w/adaptive_report.tgz"
tar -xzf "$w/adaptive_report.tgz" -C "$w/analysis"
for f in three all; do cp "$w/analysis/adaptive_report/$f.csv" "$d/lf_research/adaptive_$f.csv";done
