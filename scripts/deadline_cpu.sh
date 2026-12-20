#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s="${LF_SCORING_SESSION:?Colab CPU with restored DEV}"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/deadline_code.tgz" "$d/leftloop"
"$cli" upload -s "$s" "$w/deadline_code.tgz" /content/deadline_code.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar -xzf /content/deadline_code.tgz; OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.confirm_deadline'
"$cli" download -s "$s" /content/pac18/majority404.tgz "$w/majority404.tgz"
tar -xzf "$w/majority404.tgz" -C "$w"
