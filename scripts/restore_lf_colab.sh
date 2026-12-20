#!/usr/bin/env bash
# Restore cached DEV results onto a new Colab runtime without starting a new seed.
set -euo pipefail
cd "$(dirname "$0")/.."
s="${1:?Colab session name}"
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
b="$d/colab_runs/llada_continued"
cli="$HOME/bienkieu_env/bin/colab"
invoke_lf_colab() {
    for trial in 1 2 3; do
        if "$cli" "$@" </dev/null; then return 0; fi
        sleep 5
    done
    return 1
}
invoke_lf_colab upload -s "$s" /tmp/llada18xfer.tar.gz /content/llada18xfer.tar.gz
invoke_lf_colab upload -s "$s" "$b/sweep18.remote.tar.gz" /content/llada_sweep_backup.tar.gz
invoke_lf_colab upload -s "$s" "$b/round2.remote.tar.gz" /content/round2.remote.tar.gz
invoke_lf_colab upload -s "$s" "$d/restore_round.py" /content/restore_round.py
invoke_lf_colab upload -s "$s" "$d/restore_round2_colab.py" /content/restore_round2_colab.py
invoke_lf_colab ssh -s "$s" -- bash -c 'set -e; python3 /content/restore_round.py; python3 /content/restore_round2_colab.py'
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/restore12.tgz" "$d/leftloop" -C "$w" lf19
invoke_lf_colab upload -s "$s" "$w/restore12.tgz" /content/restore12.tgz
invoke_lf_colab ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar --skip-old-files -xzf /content/restore12.tgz; test "$(ls lf19/bank404/records/*.json | wc -l)" = 30'
if [[ "${LF_SCORING_ONLY:-0}" == 1 ]]; then
    echo "$s" > "$w/scoring_session"
else
    invoke_lf_colab ssh -s "$s" -- nvidia-smi --query-gpu=name,memory.total --format=csv
    echo "$s" > "$w/session"
fi
