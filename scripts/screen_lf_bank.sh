#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=${LF_SCORING_SESSION:-$(cat "$w/session")}
phase="${1:?phase}"
[[ "$phase" =~ ^targets[0-9]+$ ]]
COPYFILE_DISABLE=1 tar -czf "$w/$phase.in.tgz" "$d/leftloop/audit.py" "$d/leftloop/record.py" "$d/leftloop/screen_bank.py" "$d/leftloop/${phase}_design.json"
"$cli" upload -s "$s" "$w/$phase.in.tgz" /content/"$phase".in.tgz
"$cli" ssh -s "$s" -- bash -c "set -e; cd /content/pac18; tar -xzf /content/$phase.in.tgz; env USE_TF=0 PYTHONPATH=/content/pac18/deps HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.screen_bank $phase"
"$cli" download -s "$s" "/content/pac18/$phase.tar.gz" "$w/$phase.tar.gz"
tar -xzf "$w/$phase.tar.gz" -C "$w/lf19"
mkdir -p "$w/analysis/$phase"
cp "$w/lf19/$phase/analysis/"* "$w/analysis/$phase/"
cat "$w/analysis/$phase/promote.json"
