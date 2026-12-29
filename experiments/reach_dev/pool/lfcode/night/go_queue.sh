#!/bin/bash
# usage: bash go_queue.sh env name     works through the lines of queue_NAME.txt (module plan part) on one of my cards. Lines may be added while it runs; the card stays reserved while the list is empty; the line `stop` ends it.
cd ~/dc_headstrat; source ./$1; Q=queue_$2.txt; D=queue_$2.done; touch $Q $D; trap hold EXIT; export NIGHT_END=23:59
while :; do
  read -r mod plan part < <(sed -n "$(( $(wc -l < $D) + 1 ))p" $Q)
  [ -z "$mod" ] && { hold; sleep 4; continue; }
  [ "$mod" = stop ] && break
  case $plan in dream*) export HF_HUB_CACHE=/dev/shm/dc_night_hf;; *) export HF_HUB_CACHE=$HOME/dc_hf;; esac
  for try in 1 2 3; do
    release; echo START $mod $plan $part $(date +%T)
    $PY -u -m experiments.reach_dev.pool.lfcode.$mod $plan $part && break
    echo RESTART $mod $plan $try $(date +%T); sleep 10
  done
  echo "$mod $plan $part $(date +%T)" >> $D
done
echo QUEUE_DONE $(date +%T)
