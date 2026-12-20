#!/usr/bin/env bash
# Drives an existing session over SSH (colab exec hung on kernel connect), syncs, releases.
cd "$(dirname "$0")"; C="$HOME/bienkieu_env/bin/colab"; s=strat21
export COLAB_CLI_REQUEST_TIMEOUT=60
release() { $C stop -s $s </dev/null 2>&1 | tail -1; }
rpy() { timeout "$2" $C ssh -s $s -- python3 "$1" </dev/null 2>&1; }
for f in setup_exec.py status_exec.py; do $C upload -s $s $f /content/$f </dev/null >/dev/null 2>&1 || { echo "upload failed $f"; release; exit 6; }; done
rpy /content/setup_exec.py 180 | tail -3 > setup.out; cat setup.out
grep -q STARTED setup.out || { echo 'setup failed'; release; exit 7; }
fail=0
for i in $(seq 1 100); do
  sleep 60
  out=$(rpy /content/status_exec.py 60)
  state=$(echo "$out" | grep -o 'STATE [A-Z]* [0-9]*')
  if [ -z "$state" ]; then fail=$((fail+1)); echo "$(date +%T) no status ($fail)"; [ $fail -ge 4 ] && { echo 'session lost'; exit 8; }; continue; fi
  fail=0; echo "$(date +%T) $state"
  if (( i % 3 == 0 )) || [[ "$state" != *RUNNING* ]]; then
    $C download -s $s /content/cells.tgz cells.tgz </dev/null >/dev/null 2>&1 && tar -xzf cells.tgz && echo "$(date +%T) synced"
  fi
  [[ "$state" == *DONE* ]] && { release; echo FINISHED; exit 0; }
  [[ "$state" == *DEAD* ]] && { echo "$out" | tail -20; release; exit 9; }
done
release; echo 'monitor limit'
