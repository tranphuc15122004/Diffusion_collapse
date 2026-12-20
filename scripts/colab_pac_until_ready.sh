#!/usr/bin/env bash
# Wait out the current batch, then submit another batch only on exhaustion.
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${CONTINUE_AFTER_PID:-}" ]]; then
    while kill -0 "$CONTINUE_AFTER_PID" 2>/dev/null; do
        if [[ -s "$CURRENT_RUN/requests-$CONTINUE_AFTER_PID/winner" ]]; then exit 0; fi
        sleep 2
    done
    if [[ -s "$CURRENT_RUN/requests-$CONTINUE_AFTER_PID/winner" ]]; then exit 0; fi
    grep -q 'Exhausted 200 attempts' "$CURRENT_RUN/launcher.log" || exit 3
fi
while true; do
    rc=0
    MAX_ATTEMPTS=200 FIRST_ATTEMPT=1 bash scripts/launch_colab_pac.sh || rc=$?
    if [[ "$rc" != 5 ]]; then exit "$rc"; fi
done
