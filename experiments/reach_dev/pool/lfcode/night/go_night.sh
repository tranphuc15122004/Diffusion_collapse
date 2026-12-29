#!/bin/bash
# usage: bash go_night.sh env part [dream]   the night plan on one of my cards, no laptop needed. Restarted after a crash; finished cells are skipped; the card stays reserved at the end.
# with a third argument it first waits for Dream's weights (my earlier run goes on meanwhile) and tries Dream on a few cells
cd ~/dc_headstrat; source ./$1; PART=$2; trap hold EXIT
if [ -n "$3" ]; then for i in $(seq 1 240); do grep -q "GOT dream" get_dream.log && break; sleep 10; done; fi
pkill -f "^bash go_final[.]sh $1 "; [ "$1" = env.sh ] && pkill -f "^bash go_peek[.]sh"; sleep 1
if [ "$PART" = 0 ]; then pkill -f "pool[.]lfcode[.]run_open final_chat 0 2"; else pkill -f "pool[.]lfcode[.]run_open final_few 1 2"; fi; sleep 3
run() {
  for try in 1 2 3 4; do
    release
    case $1 in dream*) export HF_HUB_CACHE=/dev/shm/dc_night_hf;; *) export HF_HUB_CACHE=$HOME/dc_hf;; esac
    $PY -u -m experiments.reach_dev.pool.lfcode.run_night $1 $PART && return
    echo RESTART $1 $try $(date +%T); sleep 20
  done
}
score() { [ "$PART" = 0 ] && [ -f night_score.py ] && HF_HUB_CACHE=/dev/shm/dc_night_hf timeout 900 $PY -u night_score.py >> night_score.log 2>&1; }
[ -n "$3" ] && [ ! -d night_smoke_dream ] && run dream_smoke
run llada_a; run dream_a; score; run llada_b; run dream_b; score; run llada_c; sleep 45; score
echo NIGHT_DONE $(date +%T)
