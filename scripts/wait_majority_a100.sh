#!/usr/bin/env bash
# After a timeout, reconcile assignments before retrying. Never stop a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PAC_OUTPUT="$PWD/experiments/reach_dev/colab_runs/leftruns/reconnectM"
export PAC_A100_ONLY=1 PAC_PROVISION_ONLY=1 COLAB_SESSION=lfm20 PAC_PACKAGE=/tmp/llada18xfer.tar.gz
cli="$HOME/bienkieu_env/bin/colab"
if [[ -n "${1:-}" ]]; then
    while kill -0 "$1" 2>/dev/null; do sleep 3; done
fi
while true; do
    if [[ -n "$(find "$PAC_OUTPUT" -name winner -size +0c -print -quit)" ]]; then exit 0; fi
    last=$(ls -td "$PAC_OUTPUT"/requests-* | head -1)
    if grep -Eiq 'HTTP (401|403|412|429)|quota exceeded|rate limit|not authenticated|login required|precondition failed' "$last"/*.log; then echo 'Check entitlement or quota'; exit 4; fi
    if ! status=$("$cli" sessions 2>&1); then sleep 10; continue; fi
    echo "$status"
    if echo "$status" | grep -E '^\[lfm20-[0-9]+-[0-9]+\].*Hardware: .*A100' >/dev/null; then
        session=$(echo "$status" |grep -E '^\[lfm20-[0-9]+-[0-9]+\].*Hardware: .*A100'|head -1 | cut -d']' -f1 |cut -c2-)
        printf '%s A100\n' "$session" > "$last/reconciled"
        mv "$last/reconciled" "$last/winner"
        exit 0
    fi
    if [[ "$status" != *"No active sessions"* ]]; then echo 'Check active session'; exit 3; fi
    rc=0
    bash scripts/colab_pac_until_ready.sh || rc=$?
    if [[ "$rc" == 0 ]]; then exit 0; fi
    last=$(ls -td "$PAC_OUTPUT"/requests-* | head -1)
    if ! grep -Eiq 'timed out|read timeout|HTTP 503' "$last"/*.log; then exit "$rc"; fi
    sleep 10
done
