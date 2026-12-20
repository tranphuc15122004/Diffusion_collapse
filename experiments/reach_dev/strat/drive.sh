#!/usr/bin/env bash
# Owns one L4 session: provision, run, sync every 3 minutes, release. Stops if credit is low.
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"; C="$HOME/bienkieu_env/bin/colab"; s=strat21
export COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=60
for n in $(seq 1 60); do
  if $C new -s $s --gpu L4 </dev/null >alloc.log 2>&1; then got=1; break; fi
  grep -Eiq 'HTTP (401|403|412|429)|quota|rate limit' alloc.log && { tail -1 alloc.log; exit 4; }
  sleep 20
done
[ -n "$got" ] || { echo 'no L4'; exit 5; }
echo "$(date +%T) got $s"
release() { $C stop -s $s </dev/null 2>&1 | tail -1; }
COPYFILE_DISABLE=1 tar --no-xattrs -czf /tmp/strat.tgz -C "$root" experiments/reach_dev/strat/run.py experiments/reach_dev/rollout.py experiments/reach_dev/policy.py
mkdir -p strat_cells; COPYFILE_DISABLE=1 tar --no-xattrs -czf /tmp/done.tgz strat_cells
put() { for t in 1 2 3; do $C upload -s $s "$1" "$2" </dev/null >/dev/null 2>&1 && return 0; sleep 5; done; echo "upload failed $1"; release; exit 6; }
put /tmp/llada18xfer.tar.gz /content/base.tgz; put /tmp/strat.tgz /content/strat.tgz; put /tmp/done.tgz /content/done.tgz
put "$root/configs/split_manifest.json" /content/split_manifest.json; put "$root/data/frozen/coverageqa.jsonl" /content/coverageqa.jsonl
$C exec -s $s -f setup_exec.py --timeout 160 </dev/null 2>&1 | tail -3 | tee setup.out
grep -q STARTED setup.out || { echo 'setup failed'; release; exit 7; }
fail=0
for i in $(seq 1 110); do
  sleep 50
  out=$($C exec -s $s -f status_exec.py --timeout 90 </dev/null 2>&1)
  state=$(echo "$out" | grep -o 'STATE [A-Z]* [0-9]*')
  if [ -z "$state" ]; then fail=$((fail+1)); echo "$(date +%T) no status ($fail)"; [ $fail -ge 4 ] && { echo 'session lost'; exit 8; }; continue; fi
  fail=0
  if (( i % 3 == 0 )) || [[ "$state" != *RUNNING* ]]; then
    $C download -s $s /content/cells.tgz cells.tgz </dev/null >/dev/null 2>&1 && tar -xzf cells.tgz && echo "$(date +%T) synced $state"
  fi
  [[ "$state" == *DONE* ]] && { release; echo FINISHED; exit 0; }
  [[ "$state" == *DEAD* ]] && { echo "$out" | tail -20; release; exit 9; }
done
$C download -s $s /content/cells.tgz cells.tgz </dev/null >/dev/null 2>&1 && tar -xzf cells.tgz
release; echo 'monitor limit'
