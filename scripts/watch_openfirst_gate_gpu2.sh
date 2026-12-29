#!/usr/bin/env bash
# Run from dc_headstrat. Controller performs CPU-only checks. GPU work goes
# exclusively through the existing GPU 2 worker. No test cells or new accounts.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/bk_env/bin/python"
out=of_gate_audit
mkdir -p "$out"
exec 9>"$out/controller.lock"
flock -n 9 || exit 1
queue=queue_g2.txt
donefile=queue_g2.done

verify_worker() {
  local uuid
  uuid=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
  [[ "$uuid" == GPU-b71aa699-b956-12eb-ded3-7590ec6c9937 ]]
  grep -Fq "CUDA_VISIBLE_DEVICES=$uuid" env.sh
  pgrep -fx 'bash go_queue.sh env.sh g2' >/dev/null
  if grep -q '^stop' "$queue"; then echo "Worker stopping"; exit 1; fi
}

finished() {
  grep -q "^openfirst_gate_dev $1 0 " "$donefile"
}

enqueue() {
  local line="openfirst_gate_dev $1 0"
  verify_worker
  if ! grep -Fqx "$line" "$queue"; then
    printf '%s\n' "$line" >> "$queue"
    echo "$(date +%T) added $1"
  fi
}

score() {
  local model=$1 n=$2 split=$3 f
  f="$out/${model}_${n}_${split}.json"
  "$py" -m experiments.reach_dev.pool.lfcode.openfirst_gate_score "$model" "$n" "$split" >"$f.tmp"
  mv "$f.tmp" "$f"
  echo "$(date +%T) scored $model $n $split"
}

passed() {
  "$py" -c 'import sys,json; r=json.load(open(sys.argv[1]));sys.exit(0 if r["pass_all"] and r["split"]=="dev_touched" and r["n"]==30 and r["seeds"]==[1] else 1)' "$out/${1}_1_dev_touched.json"
}

# Check each model independently. On a failed score (missing cell or mismatch)
# never escalate that model. The GPU runner also verifies the gate itself.
for ((t=0; t<1100; t++)); do
  complete=0
  for m in dream llada; do
    if ! finished "${m}_one"; then continue; fi
    if [[ "$m" == llada ]] && ! finished llada_det; then continue; fi
    main="$out/${m}_1_dev_touched.json"
    if [[ ! -f "$main" ]]; then
      score "$m" 1 dev_touched
    fi
    if passed "$m"; then
      if ! finished "${m}_extra"; then
        enqueue "${m}_extra"
        continue
      fi
      if [[ ! -f "$out/${m}_3_dev_touched.json" ]]; then score "$m" 3 dev_touched; fi
    fi
    ((complete+=1))
  done
  if [[ $complete -eq 2 ]]; then break; fi
  sleep 8
done
[[ $complete -eq 2 ]] || exit 2
echo "$(date +%T) Primary gates complete"
