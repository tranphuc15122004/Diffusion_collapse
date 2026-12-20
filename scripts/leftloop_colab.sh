#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cli="$HOME/bienkieu_env/bin/colab"
s="${1:?session}"
phase="${2:?phase}"
d=experiments/reach_dev
bundle="$d/colab_runs/llada_continued"
work="$PWD/$d/colab_runs/leftruns"
mkdir -p "$work/lf19"
retry_lf(){
    for i in 1 2 3; do
        "$cli" "$@" < /dev/null && return 0
        sleep 5
    done
    return 1
}
if [[ ! -s "$work/session" || "$(cat "$work/session")" != "$s" ]]; then
    retry_lf upload -s "$s" /tmp/llada18xfer.tar.gz /content/llada18xfer.tar.gz
    retry_lf upload -s "$s" "$bundle/sweep18.remote.tar.gz" /content/llada_sweep_backup.tar.gz
    retry_lf upload -s "$s" "$bundle/round2.remote.tar.gz" /content/round2.remote.tar.gz
    retry_lf exec -s "$s" -f "$d/restore_round.py" --timeout 120
    retry_lf exec -s "$s" -f "$d/restore_round2_colab.py" --timeout 120
    echo "$s" > "$work/session"
fi
cp "$d/leftloop/$phase.json" "$work/lf19/plan.json"
COPYFILE_DISABLE=1 tar -czf "$work/lf19_in.tgz" "$d/leftloop" -C "$work" lf19
retry_lf upload -s "$s" "$work/lf19_in.tgz" /content/lf19_in.tgz
follow_lf(){
    "$cli" exec -s "$s" -f "$d/leftloop/start.py" --timeout 240 < /dev/null >> "$work/$phase.stream.log" 2>&1
}
follow_lf &
watcher=$!
sleep 30
while true; do
    if "$cli" download -s "$s" "/content/pac18/lf19/$phase/snapshot.tar.gz" "$work/$phase.tmp" > /dev/null 2>&1; then
        tar -xzf "$work/$phase.tmp" -C "$work"
        mv "$work/$phase.tmp" "$work/$phase.tar.gz"
        date
        cat "$work/lf19/$phase/progress.json"; echo
        if grep -q '"state": "DONE"' "$work/lf19/$phase/progress.json"; then exit 0; fi
        if grep -q '"state": "FAILED"' "$work/lf19/$phase/progress.json"; then exit 4; fi
    else
        if "$cli" download -s "$s" "/content/pac18/lf19/$phase/job.log" "$work/$phase.log" >/dev/null 2>&1; then
            tail -c 320 "$work/$phase.log"; echo
            if grep -Eq 'AssertionError|ModuleNotFoundError|CUDA out of memory' "$work/$phase.log"; then exit 4; fi
        else
            status=$("$cli" sessions) || continue
            if [[ "$status" != *"[$s]"* ]]; then echo 'SESSION LOST'; exit 3; fi
        fi
    fi
    if ! kill -0 "$watcher" 2>/dev/null; then
        wait "$watcher" || true
        if ! grep -q "PHASE_DONE $phase" "$work/$phase.stream.log"; then
            follow_lf &
            watcher=$!
        fi
    fi
    sleep 45
done
