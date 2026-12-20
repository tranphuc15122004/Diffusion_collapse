#!/usr/bin/env bash
# Only transfer from the VM. No model or scoring runs on the host.
set -euo pipefail
cd "$(dirname "$0")/.."
colab="$HOME/bienkieu_env/bin/colab"
session="${COLAB_SESSION:-pac18-42-95944}"
dir="$PWD/experiments/reach_dev/colab_runs/llada_timed_20261218"
mkdir -p "$dir"
"$colab" exec -s "$session" -f experiments/reach_dev/export_timed_colab.py --timeout 120
"$colab" download -s "$session" /content/pac18/timed18.tar.gz "$dir/latest.tar.gz.part"
tar -tzf "$dir/latest.tar.gz.part" >/dev/null
mv "$dir/latest.tar.gz.part" "$dir/latest.tar.gz"
tar -xzf "$dir/latest.tar.gz" -C "$dir"
cat "$dir/timed18/progress.json"
