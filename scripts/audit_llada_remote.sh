#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
s="${1:?session required}"
cli="$HOME/bienkieu_env/bin/colab"
dir="$PWD/experiments/reach_dev/colab_runs/llada_continued"
mkdir -p "$dir"
"$cli" exec -s "$s" -f experiments/reach_dev/run_audit_colab.py --timeout 240
"$cli" download -s "$s" /content/pac18/audit18.tar.gz "$dir/audit18.tmp"
tar -xzf "$dir/audit18.tmp" -C "$dir"
mv "$dir/audit18.tmp" "$dir/audit18.tar.gz"
