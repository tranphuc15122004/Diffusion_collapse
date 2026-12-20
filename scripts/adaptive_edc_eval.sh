#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=${LF_OPT_SESSION:-$(cat "$w/session")}
[[ "$1" =~ ^[0-9]+$ ]]
p=targets_adaptive$1
job=adaptive_edc_eval
"$cli" upload -s "$s" "$d/leftloop/$job.py" "/content/pac18/$d/leftloop/$job.py"
"$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.$job $p"
"$cli" download -s "$s" "/content/pac18/${p}_edc.tgz" "$w/${p}_edc.tgz"
tar -xzf "$w/${p}_edc.tgz" -C "$w/analysis"
for f in checks.json ablation.csv; do cp "$w/analysis/${p}_edc/$f" "$d/lf_research/edc${1}_$f";done
