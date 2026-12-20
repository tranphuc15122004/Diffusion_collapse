#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
"$cli" upload -s "$s" "$d/leftloop/adaptive_diagnose.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_diagnose.py
"$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_diagnose"
"$cli" download -s "$s" /content/pac18/adaptive_diag.tgz "$w/adaptive_diag.tgz"
tar -xzf "$w/adaptive_diag.tgz" -C "$w/analysis"
