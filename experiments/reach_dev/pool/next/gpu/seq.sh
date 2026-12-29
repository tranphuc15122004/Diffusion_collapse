# A card with room for one model: loads the models by turns, each for the jobs that wait for it. When nothing waits, the next job of later/ joins. Ends when the file `over` appears.
cd /content/next || exit 2
while [ ! -e over ]; do
  busy=0
  for n in llada dream; do
    wait=0; for j in jobs/*.py; do [ -e "${j%.py}.$n" ] || wait=1; done
    [ $wait = 1 ] && [ ! -e over ] && { busy=1; ONCE=1 python3 -u serve.py $n >> serve.log 2>&1; }
  done
  [ $busy = 1 ] && continue
  next=$(ls later/*.py 2> /dev/null | head -1)
  if [ -n "$next" ]; then mv "$next" jobs/; else sleep 5; fi
done
