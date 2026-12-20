#!/usr/bin/env bash
# Controller only. Leave every GPU running on exit.
set -euo pipefail
cd "$(dirname "$0")/.."
s="${1:?Colab session required}"
cli="$HOME/bienkieu_env/bin/colab"
dir=experiments/reach_dev
retry_cli(){
    for j in 1 2 3 4; do
        "$cli" "$@" </dev/null && return 0
        sleep 4
    done
    return 1
}
retry_cli upload -s "$s" /tmp/llada18xfer.tar.gz /content/llada18xfer.tar.gz
retry_cli upload -s "$s" "$dir/colab_runs/recovered18/checkpoint.tar.gz" /content/llada_sweep_backup.tar.gz
retry_cli exec -s "$s" -f "$dir/restore_round.py" --timeout 120
retry_cli exec -s "$s" -f "$dir/continue_colab.py" --timeout 90
