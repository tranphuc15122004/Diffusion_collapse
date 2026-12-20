#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
s=$(cat "$w/session")
cli=$HOME/bienkieu_env/bin/colab
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/ca_prepare.tgz" -C "$w" analysis/targets_adaptive{1,2,3,4,5,6,7,8}/audit.json
"$cli" upload -s "$s" "$w/ca_prepare.tgz" /content/ca_prepare.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e;cd /content/pac18
tar -xzf /content/ca_prepare.tgz
for j in {1..8}; do mkdir -p lf19/targets_adaptive$j/analysis;cp analysis/targets_adaptive$j/audit.json lf19/targets_adaptive$j/analysis;done
sed "s/leftloop.boot/leftloop.cache_only/; /leftloop.run/d" experiments/reach_dev/leftloop/boot.py >experiments/reach_dev/leftloop/cache_only.py
nohup env PYTHONPATH=/content/pac18/deps USE_TF=0 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.cache_only >/content/ca_model.log 2>&1 </dev/null &
echo $!;sleep 1'
