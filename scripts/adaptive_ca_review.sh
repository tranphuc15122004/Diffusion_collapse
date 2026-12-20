#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/scoring_session")
for k in "$@";do [[ "$k" =~ ^[0-9]+$ ]];done
tag=ca_review$1
f="$d/leftloop/adaptive_ca_select.py"
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
"$cli" ssh -s "$s" -- bash -c "cd /content/pac18;OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_ca_select $*"
"$cli" download -s "$s" "/content/pac18/$tag.tgz" "$w/$tag.tgz"
tar -xzf "$w/$tag.tgz" -C "$w/analysis"
for file in summary.csv contrast.csv checks.json;do cp "$w/analysis/$tag/$file" "$d/lf_research/${tag}_$file";done
