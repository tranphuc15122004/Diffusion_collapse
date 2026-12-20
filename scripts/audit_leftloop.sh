#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
work="$d/colab_runs/leftruns"
s=$(cat "$work/session")
cli="$HOME/bienkieu_env/bin/colab"
mkdir -p "$work/analysis"
"$cli" exec -s "$s" -f "$d/leftloop/audit.py" --timeout 210
"$cli" download -s "$s" /content/pac18/lf_audit.tar.gz "$work/analysis/latest.tmp"
tar -xzf "$work/analysis/latest.tmp" -C "$work/analysis"
mv "$work/analysis/latest.tmp" "$work/analysis/latest.tar.gz"
