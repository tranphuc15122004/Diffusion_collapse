#!/bin/bash
# usage: wait_plan.sh plan   ends when both cards have finished the named plan, or when something needs a look (failed gate, cells left out, no run alive)
dead=0
for i in $(seq 1 150); do
  r=$(timeout 25 ssh -o ConnectTimeout=12 aiotlab_3gpus_maianh "cd ~/dc_headstrat; for f in night_0.log night_1.log; do tr '\r' '\n' < \$f | grep -a -c '^PLAN DONE $1 '; done; cat night_0.log night_1.log | tr '\r' '\n' | grep -a -cE 'LEFT OUT|GATE.*FAILED|RESTART [a-z_]* 4'; pgrep -fc '[l]fcode.run_night|[n]ight_score'; ls night_dev night_test night_dev_dream night_test_dream night_fresh 2>/dev/null | wc -l" 2>/dev/null | tr '\n' ' ')
  set -- "$1" $r
  if [ -n "$6" ]; then
    [ "$2" -ge 1 ] && [ "$3" -ge 1 ] && { echo "BOTH CARDS FINISHED $1, cells $6, $(date +%T)"; exit 0; }
    [ "$4" -ge 1 ] && { echo "NEEDS A LOOK: $4 warning lines, cells $6, $(date +%T)"; exit 1; }
    if [ "$5" -lt 1 ]; then dead=$((dead+1)); else dead=0; fi
    [ $dead -ge 4 ] && { echo "NO RUN ALIVE, cells $6, $(date +%T)"; exit 1; }
  fi
  sleep 45
done
echo "STILL RUNNING after the waiter's limit: $r $(date +%T)"; exit 2
