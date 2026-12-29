#!/bin/bash
# usage: bash go_final.sh env part     second plan (PREREG_FINAL.md) on one of my cards, no laptop needed. It waits for the first plan to end on that card, runs one question of everything, checks it, then the plan.
# Finished cells are skipped, a crash is restarted, the card stays reserved at the end. Part 0 takes LLaDA first and then helps with Dream from the other end of its list; part 1 the other way round.
cd ~/dc_headstrat; while pgrep -f "go_parts.sh $1 $2" > /dev/null; do sleep 10; done
source ./$1; PART=$2; trap hold EXIT; export NIGHT_END=23:59
run() {
  for try in 1 2 3 4; do
    release
    case $1 in dream*) export HF_HUB_CACHE=/dev/shm/dc_night_hf;; *) export HF_HUB_CACHE=$HOME/dc_hf;; esac
    $PY -u -m experiments.reach_dev.pool.lfcode.run_final $1 $2 && return
    echo RESTART $1 $try $(date +%T); sleep 15
  done
}
[ "$PART" = 0 ] && M="llada dream" || M="dream llada"
run ${M%% *}_check 0
$PY final_check.py ${M%% *} || { echo CHECK FAILED $(date +%T); exit 1; }
p=0; for m in $M; do run ${m}_final $p; p=1; done
echo FINAL_DONE $(date +%T)
