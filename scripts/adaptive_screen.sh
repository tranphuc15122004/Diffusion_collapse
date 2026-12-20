#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
stage="${1:?stage}"
[[ "$stage" =~ ^[0-9]+$ ]]
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/adaptive_code.tgz" "$d"/leftloop/adaptive*.py
"$cli" upload -s "$s" "$w/adaptive_code.tgz" /content/adaptive_code.tgz
"$cli" ssh -s "$s" -- bash -c "set -e; cd /content/pac18; tar -xzf /content/adaptive_code.tgz; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.adaptive_screen $stage"
"$cli" download -s "$s" "/content/pac18/adaptive$stage.tgz" "$w/adaptive$stage.tgz"
tar -xzf "$w/adaptive$stage.tgz" -C "$w/analysis"
