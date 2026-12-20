#!/usr/bin/env bash
# Upload the runner to an already-provisioned Colab session and start it in the background.
set -euo pipefail
cd "$(dirname "$0")/../../.."
s="${1:?session}"; cli="$HOME/bienkieu_env/bin/colab"
COPYFILE_DISABLE=1 tar --no-xattrs -czf /tmp/strat.tgz experiments/reach_dev/strat/run.py experiments/reach_dev/rollout.py experiments/reach_dev/policy.py
"$cli" upload -s "$s" /tmp/strat.tgz /content/strat.tgz </dev/null
"$cli" ssh -s "$s" -- bash -c 'set -e; cd /content/pac18; tar -xzf /content/strat.tgz
nohup env PYTHONPATH=/content/pac18:/content/pac18/deps USE_TF=0 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 python3 -u -m experiments.reach_dev.strat.run /content/pac18/strat_cells --minutes '"${2:-25}"' >/content/strat.log 2>&1 </dev/null &
echo started; sleep 1' </dev/null
