#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s=$(cat "$w/session")
cli="$HOME/bienkieu_env/bin/colab"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/eos_guard_code.tgz" "$d/leftloop"/adaptive*.py
"$cli" upload -s "$s" "$w/eos_guard_code.tgz" /content/eos_guard_code.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar -xzf /content/eos_guard_code.tgz; OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.adaptive_eos_screen guard'
"$cli" download -s "$s" /content/pac18/eos_guard.tgz "$w/eos_guard.tgz"
tar -xzf "$w/eos_guard.tgz" -C "$w/analysis"
