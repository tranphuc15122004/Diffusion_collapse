#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/session")
COPYFILE_DISABLE=1 tar -czf "$w/bank_source.tgz" "$d/leftloop/bank.py" "$d/leftloop/replay.py" "$d/leftloop/bank404.json"
"$cli" upload -s "$s" "$w/bank_source.tgz" /content/bank_source.tgz
"$cli" ssh -s "$s" -- bash -c 'set -e;cd /content/pac18;tar -xzf /content/bank_source.tgz; mkdir -p lf19/bank404; if test -f lf19/bank404/pid && kill -0 "$(cat lf19/bank404/pid)" 2>/dev/null; then echo "bank process already present";exit 0;fi
nohup env PYTHONPATH=/content/pac18/deps USE_TF=0 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 python3 -u -m experiments.reach_dev.leftloop.bank >> lf19/bank404/job.log 2>&1 </dev/null &
echo $! >lf19/bank404/pid; sleep 2;cat lf19/bank404/pid;tail -4 lf19/bank404/job.log'
while true; do
  sleep 25
  if "$cli" download -s "$s" /content/pac18/lf19/bank404/snapshot.tar.gz "$w/bank404.tmp" > /dev/null 2>&1; then
    tar -xzf "$w/bank404.tmp" -C "$w"
    mv "$w/bank404.tmp" "$w/bank404.tar.gz"
    cat "$w/lf19/bank404/progress.json"; echo
    if grep -q '"state": "DONE"' "$w/lf19/bank404/progress.json"; then exit 0; fi
    if grep -q '"state": "FAILED"' "$w/lf19/bank404/progress.json"; then exit 4; fi
  else
    "$cli" download -s "$s" /content/pac18/lf19/bank404/job.log "$w/bank404.log" && tail -3 "$w/bank404.log" || true
  fi
done
