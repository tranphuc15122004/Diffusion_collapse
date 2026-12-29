#!/bin/bash
# usage: bash go_post.sh env part    Det with positions ranked after the top-p cut (the partner's Phase C setting), both models, CoverageQA test questions; the card stays reserved
cd ~/dc_headstrat; source ./$1; trap hold EXIT
run() {
  for try in 1 2 3; do release; $PY -u -m experiments.reach_dev.pool.lfcode.run_night $1 $2 && return; echo RESTART $1 $try $(date +%T); sleep 10; done
}
export NIGHT_END=08:40
export HF_HUB_CACHE=/dev/shm/dc_night_hf; run dream_e $2; touch post_$2.done
export HF_HUB_CACHE=$HOME/dc_hf; run llada_e $2
echo POST_DONE $(date +%T)
