#!/usr/bin/env bash
# While the machine is held, copies results and logs back every ninety seconds. Never replaces a longer copy by a shorter one. usage: pull.sh [once]
cd "$(dirname "$0")" || exit 2
C="$HOME/bienkieu_env/bin/colab"; mkdir -p out
[ "$1" = once ] || for _ in $(seq 16000); do [ -e ready ] && [ -s session ] && break; pgrep -f "bash get2.sh" > /dev/null || exit 4; sleep 2; done
while [ -s session ]; do
  s=$(cat session)
  for f in serve.log fetch.log out/b0_llada.jsonl out/b0_dream.jsonl out/a1_llada.jsonl out/a1_dream.jsonl out/s1_llada.jsonl out/s1_dream.jsonl out/n1_llada.jsonl out/n1_dream.jsonl out/a2_llada.jsonl out/a2_dream.jsonl out/a3_llada.jsonl out/a3_dream.jsonl out/d1_llada.jsonl out/d1_dream.jsonl out/b1A_llada.jsonl out/b1A_dream.jsonl out/b1B_llada.jsonl out/b1B_dream.jsonl; do
    if "$C" download -s "$s" "/content/next/$f" "part.$$" < /dev/null > /dev/null 2>&1; then
      new=$(wc -c < "part.$$"); old=$(cat "$f" 2> /dev/null | wc -c); [ "$new" -ge "$old" ] && mv "part.$$" "$f"
    fi
  done; rm -f "part.$$"
  [ "$1" = once ] && exit 0
  sleep 90
done
