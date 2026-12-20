#!/usr/bin/env bash
# Read the atomic prompt-level archive via the Colab file API. No kernel connection required.
set -euo pipefail
cd "$(dirname "$0")/.."
cli="$HOME/bienkieu_env/bin/colab"
s="${1:?session required}"
dir="$PWD/experiments/reach_dev/colab_runs/llada_continued"
mkdir -p "$dir"
tmp="$dir/round2.remote.$$.tmp"
for failure in 1 2 3 4; do
    if "$cli" download -s "$s" /content/pac18/round2/checkpoint.tar.gz "$tmp" && tar -tzf "$tmp" >/dev/null; then
        tar -xzf "$tmp" -C "$dir" round2
        mv "$tmp" "$dir/round2.remote.tar.gz"
        date
        cat "$dir/round2/progress.json"
        echo
        exit 0
    fi
    sleep 8
done
exit 1
