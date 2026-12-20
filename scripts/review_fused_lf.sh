#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
s="${LF_SCORING_SESSION:?Colab scoring runtime}"
cli="$HOME/bienkieu_env/bin/colab"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/fuse_review.tgz" "$d/leftloop"
"$cli" upload -s "$s" "$w/fuse_review.tgz" /content/fuse_review.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar -xzf /content/fuse_review.tgz; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; python3 -m experiments.reach_dev.leftloop.fused_review; LF_AUDIT_PHASE=targets_fuse404 python3 experiments/reach_dev/leftloop/audit.py; python3 experiments/reach_dev/leftloop/rank_all.py'
for file in fuse404 lf_audit rank_all; do
    "$cli" download -s "$s" "/content/pac18/$file.tar.gz" "$w/$file.tar.gz"
    if [[ "$file" == fuse404 ]]; then tar -xzf "$w/$file.tar.gz" -C "$w"
    else tar -xzf "$w/$file.tar.gz" -C "$w/analysis"; fi
done
grep 'DeferredLeft' "$w/analysis/targets_fuse404/partners.csv"
