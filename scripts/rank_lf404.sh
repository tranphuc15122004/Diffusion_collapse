#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s="${LF_SCORING_SESSION:?scoring Colab runtime}"
cli="$HOME/bienkieu_env/bin/colab"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/rank404.tgz" "$d/leftloop/rank_all.py" "$d/restore_round2_colab.py" -C "$w" lf19
"$cli" upload -s "$s" "$w/rank404.tgz" /content/rank404.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar --warning=no-unknown-keyword -xzf /content/rank404.tgz; python3 experiments/reach_dev/restore_round2_colab.py ; OPENBLAS_NUM_THREADS=1 python3 experiments/reach_dev/leftloop/rank_all.py'
"$cli" download -s "$s" /content/pac18/rank_all.tar.gz "$w/rank_all.tar.gz"
tar -xzf "$w/rank_all.tar.gz" -C "$w/analysis"
