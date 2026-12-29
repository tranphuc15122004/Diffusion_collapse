#!/usr/bin/env bash
# Asks Colab for one A100 until it is given. usage: ask.sh NAME [requests that ask for high RAM only]        log: ask-NAME.log, result: won-NAME
# At most three requests are open at a time, a new one every ten seconds. Stops at once when the account is refused, limited or signed out.
cd "$(dirname "$0")" || exit 2
C="$HOME/bienkieu_env/bin/colab"; name=$1; high=${2:-120}
export COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=90
rm -f "halt-$name" "pause-$name"
exec >> "ask-$name.log" 2>&1
one() {
  local n=$1 shape=$2 log="req/$name-$1.log"
  if "$C" new -s "$name-$n" --gpu A100 $shape < /dev/null > "$log" 2>&1; then
    echo "$name-$n ${shape:-standard}" >> "won-$name"; touch "halt-$name"; echo "$(date +%T) #$n GOT A100 $shape"
  else
    echo "$(date +%T) #$n A100 $shape: $(grep -v '^$' "$log" | tail -1 | cut -c1-110)"
    if grep -Eiq 'HTTP (401|403)|not authenticated|login required|sign in again' "$log"; then echo "$(date +%T) STOPPED by the account, see $log"; touch "halt-$name"
    elif grep -Eiq 'HTTP 429|quota exceeded|too many requests|rate limit' "$log"; then touch "long-$name"
    elif grep -qi 'precondition failed' "$log"; then touch "pause-$name"; fi
  fi
}
for ((n = 1; n <= 3000; n++)); do
  while [ ! -e "halt-$name" ] && [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 1; done
  [ -e "halt-$name" ] && break
  if [ -e "long-$name" ]; then rm -f "long-$name"; echo "$(date +%T) limited, waiting 20 minutes"; for _ in $(seq 1200); do [ -e "halt-$name" ] && break; sleep 1; done; fi
  if [ -e "pause-$name" ]; then rm -f "pause-$name"; echo "$(date +%T) refused, waiting a minute"; sleep 60; fi
  if [ "$n" -gt "$high" ] && [ $((n % 2)) = 0 ]; then shape=; else shape=--high-mem; fi
  one "$n" "$shape" &
  for _ in 1 2 3 4 5 6 7 8 9 10; do [ -e "halt-$name" ] && break; sleep 1; done
done
wait
[ -s "won-$name" ] && echo "$(date +%T) DONE $(tr '\n' ';' < "won-$name")" && exit 0
exit 4
