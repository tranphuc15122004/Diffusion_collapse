#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
name=$1
[[ "$name" =~ ^adaptive[0-9a-z_]+$ ]]
shift
for stage in "$@"; do [[ "$stage" =~ ^[0-9]+$ ]]; done
"$cli" upload -s "$s" "$d/leftloop/adaptive_rank.py" /content/pac18/experiments/reach_dev/leftloop/adaptive_rank.py
"$cli" ssh -s "$s" -- bash -c "set -e; cd /content/pac18; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.adaptive_rank $name $*"
"$cli" download -s "$s" "/content/pac18/$name.tgz" "$w/$name.tgz"
tar -xzf "$w/$name.tgz" -C "$w/analysis"
