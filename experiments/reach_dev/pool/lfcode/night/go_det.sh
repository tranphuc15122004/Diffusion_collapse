#!/bin/bash
# usage: bash go_det.sh env part    after the night plan: Det for Dream on the CoverageQA test questions (criterion T2), then the right-opening measurement (arm gold) for both models; the card stays reserved
cd ~/dc_headstrat; source ./$1; trap hold EXIT
run() {
  for try in 1 2 3; do release; $PY -u -m experiments.reach_dev.pool.lfcode.run_night $1 $2 && return; echo RESTART $1 $try $(date +%T); sleep 10; done
}
export NIGHT_END=07:27
export HF_HUB_CACHE=/dev/shm/dc_night_hf; run dream_c $2
export HF_HUB_CACHE=$HOME/dc_hf; run llada_d $2
echo DET_DONE $(date +%T)
