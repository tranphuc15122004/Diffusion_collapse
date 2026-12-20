#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s="${LF_SCORING_SESSION:?Colab scoring session}"
"$cli" upload -s "$s" "$d/leftloop/history_screen.py" /content/pac18/experiments/reach_dev/leftloop/history_screen.py
"$cli" ssh -s "$s" -- bash -c "set -e; cd /content/pac18; env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.history_screen"
"$cli" download -s "$s" /content/pac18/history_review.tar.gz "$w/history_review.tar.gz"
tar -xzf "$w/history_review.tar.gz" -C "$w/analysis"
