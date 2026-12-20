#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
session="${1:?session}"
dir="$PWD/experiments/reach_dev/colab_runs/llada_continued"
mkdir -p "$dir"
if [[ -s "$dir/audit18/audit.json" && -s "$dir/sweep18/progress.json" ]] && grep -q '"state": "COMPLETE"' "$dir/sweep18/progress.json"; then
    if [[ "$(cat "$dir/session" 2>/dev/null || true)" == "$session" ]]; then
        exec bash scripts/fetch_llada_round2.sh "$session"
    fi
fi
colab="$HOME/bienkieu_env/bin/colab"
"$colab" exec -s "$session" -f experiments/reach_dev/sync_remote.py --timeout 100
for tag in sweep18 round2; do
    if "$colab" download -s "$session" "/content/pac18/$tag/manual_snapshot.tar.gz" "$dir/$tag.tmp"; then
        tar -xzf "$dir/$tag.tmp" -C "$dir"
        mv "$dir/$tag.tmp" "$dir/$tag.tar.gz"
    fi
done
