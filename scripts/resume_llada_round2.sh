#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
s="${1:?session}"
cli="$HOME/bienkieu_env/bin/colab"
d=experiments/reach_dev
localdir="$d/colab_runs/llada_continued"
retry_remote(){
    for i in 1 2 3 4; do
        "$cli" "$@" < /dev/null && return 0
        sleep 6
    done
    return 1
}
retry_remote upload -s "$s" /tmp/llada18xfer.tar.gz /content/llada18xfer.tar.gz
retry_remote upload -s "$s" "$localdir/sweep18.remote.tar.gz" /content/llada_sweep_backup.tar.gz
retry_remote upload -s "$s" "$localdir/round2.remote.tar.gz" /content/round2.remote.tar.gz
retry_remote exec -s "$s" -f "$d/restore_round.py" --timeout 120
retry_remote exec -s "$s" -f "$d/restore_round2_colab.py" --timeout 120
retry_remote exec -s "$s" -f "$d/continue_colab.py" --timeout 90
echo "$s" > "$localdir/session"
sleep 120
while bash scripts/fetch_llada_round2.sh "$s"; do
    if grep -q '"stage": "COMPLETE"' "$localdir/round2/progress.json"; then echo "Done. GPU kept."; exit 0; fi
    if grep -q '"stage": "FAILED"' "$localdir/round2/progress.json"; then exit 3; fi
    sleep 90
done
exit 4
