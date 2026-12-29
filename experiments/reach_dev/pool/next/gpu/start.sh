#!/usr/bin/env bash
# Waits for the machine that get2.sh asks for, then loads it at once: code, models, and the jobs that travel in the package (b0, c1, c2). pull.sh copies the results back.
cd "$(dirname "$0")" || exit 2
C="$HOME/bienkieu_env/bin/colab"; mkdir -p out; say() { echo "$(date +%T) $*" | tee -a events.log; }
for _ in $(seq 16000); do [ -s session ] && break; pgrep -f "bash get2.sh" > /dev/null || { say "no request is running"; exit 4; }; sleep 2; done
s=$(cat session) || exit 4
up() { for k in 1 2 3 4 5; do "$C" upload -s "$s" "$1" "$2" < /dev/null > up.log 2>&1 && return 0; sleep 5; done; say "UPLOAD FAILED $1: $(tail -1 up.log | cut -c1-120)"; return 1; }
up next.tar.gz /content/next.tar.gz && up setup.sh /content/setup.sh || exit 3
for k in 1 2 3 4; do bash far.sh 'cd /content && bash setup.sh' > setup.log 2>&1 && grep -q STARTED setup.log && break; sleep 8; done
grep -q STARTED setup.log && say "SET UP $s" || { say "SETUP FAILED"; tail -5 setup.log; exit 3; }
say "$(tail -1 setup.log)"
touch ready
exit 0
