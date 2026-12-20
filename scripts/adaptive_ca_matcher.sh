#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
f=$d/leftloop/adaptive_ca_matcher.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
"$cli" ssh -s "$s" -- bash -c 'cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_ca_matcher'
"$cli" download -s "$s" /content/pac18/ca_matcher.tgz "$w/ca_matcher.tgz"
tar -xzf "$w/ca_matcher.tgz" -C "$w/analysis"
for src in "$w/analysis/ca_matcher/"*.csv;do cp "$src" "$d/lf_research/ca_matcher_$(basename "$src")";done
cat "$d/lf_research/ca_matcher_results.csv"
