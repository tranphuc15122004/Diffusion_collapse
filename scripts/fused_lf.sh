#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s="${LF_SCORING_SESSION:?Colab scoring runtime}"
cli="$HOME/bienkieu_env/bin/colab"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/fused_code.tgz" "$d/leftloop/"{fused.py,fused_metrics.py,fused_screen.py,position_expectation.py,record.py}
"$cli" upload -s "$s" "$w/fused_code.tgz" /content/fused_code.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar -xzf /content/fused_code.tgz; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.fused_screen'
"$cli" download -s "$s" /content/pac18/fusion404.tar.gz "$w/fusion404.tar.gz"
tar -xzf "$w/fusion404.tar.gz" -C "$w/analysis"
