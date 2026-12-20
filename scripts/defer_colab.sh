#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s="${LF_SCORING_SESSION:?Colab scoring runtime}"
cli="$HOME/bienkieu_env/bin/colab"
if [[ "${1:-}" == init ]]; then
    COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/defer_cpu.tgz" "$d/leftloop" -C "$w" lf19/bank404/records lf19/baselines/cells lf19/targets_fuse404/cells -C "$PWD/$d/colab_runs/llada_continued" round2/cells
    "$cli" upload -s "$s" "$w/defer_cpu.tgz" /content/defer_cpu.tgz
    "$cli" ssh -s "$s" -- bash -c 'set -e; mkdir -p /content/pac18; cd /content/pac18; tar -xzf /content/defer_cpu.tgz'
fi
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/defer_screen.tgz" "$d"/leftloop/defer_*.py
"$cli" upload -s "$s" "$w/defer_screen.tgz" /content/defer_screen.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar -xzf /content/defer_screen.tgz; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; python3 -m experiments.reach_dev.leftloop.defer_diagnostic >defer_diagnostic.log; python3 -m experiments.reach_dev.leftloop.defer_screen; python3 -m experiments.reach_dev.leftloop.defer_stress; python3 -m experiments.reach_dev.leftloop.defer_robustness; python3 -m experiments.reach_dev.leftloop.defer_strata; python3 -m experiments.reach_dev.leftloop.defer_tail; python3 -m experiments.reach_dev.leftloop.defer_finalist'
"$cli" download -s "$s" /content/pac18/concentration404.tgz "$w/concentration404.tgz"
tar -xzf "$w/concentration404.tgz" -C "$w/analysis"
