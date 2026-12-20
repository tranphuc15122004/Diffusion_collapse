#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=${LF_SCORING_SESSION:-$(cat "$w/session")}
phase="${1:?phase}"
[[ "$phase" =~ ^targets[0-9]+$ ]]
"$cli" upload -s "$s" "$d/leftloop/position_expectation.py" /content/pac18/experiments/reach_dev/leftloop/position_expectation.py
"$cli" ssh -s "$s" -- bash -c "set -e; cd /content/pac18; env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.position_expectation $phase"
for file in conditional.csv conditional.json; do
    "$cli" download -s "$s" "/content/pac18/lf19/$phase/analysis/$file" "$w/analysis/$phase/$file"
done
