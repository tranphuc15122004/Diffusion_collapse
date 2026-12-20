#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
phase=$1
[[ "$phase" =~ ^targets_adaptive[0-9]+$ ]]
"$cli" upload -s "$s" "$d/leftloop/adaptive_effect.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_effect.py
"$cli" ssh -s "$s" -- bash -c "cd /content/pac18 && OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_effect $phase"
"$cli" download -s "$s" "/content/pac18/${phase}_effects.tgz" "$w/${phase}_effects.tgz"
tar -xzf "$w/${phase}_effects.tgz" -C "$w/analysis"
