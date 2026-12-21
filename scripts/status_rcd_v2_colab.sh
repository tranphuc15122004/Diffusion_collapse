#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../results/rcd_v2_colab"
{
  date -u '+%F %T UTC'
  grep 'UTC' a100.log | tail -1
  if [[ -s results.tgz ]]; then
    echo "Results archive present, check completeness"
  elif grep -q 'Session READY' assign.log; then
    echo 'A100 allocated'
    if [[ -f main.log ]]; then
      grep -E 'ROLLOUT_META|START |DONE |FAILED|FINISHED|DEV_ONLY_STOP|Uploaded' main.log | tail -4 || true
    fi
  else
    tail -1 assign.log |cut -c1-65
  fi
} | tee -a hourly.log
if [[ -s results.tgz ]] && tar tzf results.tgz >/dev/null; then systemctl --user stop rcdv2-status.timer; fi
