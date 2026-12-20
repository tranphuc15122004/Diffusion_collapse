#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s="${1:?Restored Colab session}"
cli="$HOME/bienkieu_env/bin/colab"
"$cli" upload -s "$s" "$d/leftloop/deadline_effect.py" /content/pac18/experiments/reach_dev/leftloop/deadline_effect.py
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.deadline_effect'
"$cli" download -s "$s" /content/pac18/deadline_effect.tgz "$w/deadline_effect.tgz"
tar -xzf "$w/deadline_effect.tgz" -C "$w/analysis"
