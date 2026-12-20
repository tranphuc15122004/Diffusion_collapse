#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
phase=targets_adaptive1
"$cli" upload -s "$s" "$d/leftloop/adaptive_lock.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_lock.py
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_lock'
"$cli" download -s "$s" "/content/pac18/${phase}_lock.tgz" "$w/${phase}_lock.tgz"
tar -xzf "$w/${phase}_lock.tgz" -C "$w"
