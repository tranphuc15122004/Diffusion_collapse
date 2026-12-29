#!/usr/bin/env bash
# Asks for one A100 or G4 until it is given, then keeps it awake and hands it back: when the file `free` appears, or after HOURS (default 4). Ends only when Colab says that no machine is left.
cd "$(dirname "$0")" || exit 2
C="$HOME/bienkieu_env/bin/colab"; HOURS=${1:-4}; rm -f free session
say() { echo "$(date +%T) $*" | tee -a events.log; }
bash ask2.sh next; s=$(head -1 won-next 2> /dev/null | cut -d' ' -f1)
[ -z "$s" ] && { say "NO MACHINE"; exit 4; }
for x in $(tail -n +2 won-next | cut -d' ' -f1); do "$C" stop -s "$x" < /dev/null; say "extra machine $x handed back"; done
rm -f won-next; echo "$s" > session; say "GOT $s"
end=$(($(date +%s) + HOURS * 3600))
while [ ! -e free ] && [ "$(date +%s)" -lt "$end" ]; do  # a cell that is at work keeps the machine from being taken as idle
  "$C" exec -s "$s" -f busy.py --timeout 200 < /dev/null >> busy.log 2>&1 || sleep 10
done
for k in 1 2 3 4 5 6; do "$C" stop -s "$s" < /dev/null >> busy.log 2>&1; "$C" sessions < /dev/null 2>&1 | grep -qF "[$s]" || break; sleep 10; done
"$C" sessions < /dev/null 2>&1 | grep -qF "[$s]" && say "COULD NOT HAND BACK $s" || { say "HANDED BACK $s"; rm -f session; }
