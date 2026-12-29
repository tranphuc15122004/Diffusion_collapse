#!/bin/bash
# usage: bash go_parts.sh env part [plan]   runs of PREREG_PARTS.md on one of my cards, no laptop needed. Finished cells are skipped, a crash is restarted, the card stays reserved at the end.
# part 0 takes LLaDA first and then helps with Dream from the other end of its list; part 1 the other way round. With a third argument only that plan runs.
cd ~/dc_headstrat; source ./$1; PART=$2; trap hold EXIT; export NIGHT_END=23:59
run() {
  for try in 1 2 3 4; do
    release
    case $1 in dream*) export HF_HUB_CACHE=/dev/shm/dc_night_hf;; *) export HF_HUB_CACHE=$HOME/dc_hf;; esac
    $PY -u -m experiments.reach_dev.pool.lfcode.run_parts $1 $2 && return
    echo RESTART $1 $try $(date +%T); sleep 15
  done
}
if [ -n "$3" ]; then run $3 0
elif [ "$PART" = 0 ]; then run llada_parts 0; run dream_parts 1
else run dream_parts 0; run llada_parts 1; fi
echo PARTS_DONE $(date +%T)
