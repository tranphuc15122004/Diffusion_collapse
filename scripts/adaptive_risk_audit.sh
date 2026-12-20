#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
n=$1
[[ "$n" =~ ^[0-9]+$ ]]
phase=targets_adaptive$n
cat > "$w/redc_audit$n.py" <<PY
import subprocess,sys,os,json
os.chdir('/content/pac18')
env=dict(os.environ,OPENBLAS_NUM_THREADS='1')
assert json.load(open('lf19/$phase/progress.json'))['state']=='DONE'
for args in [['-m','experiments.reach_dev.leftloop.adaptive_risk_checks','$phase'],['-m','experiments.reach_dev.leftloop.adaptive_ca_summary','$n','12']]:
    subprocess.run([sys.executable,*args],env=env,check=True)
PY
"$cli" exec -s "$s" -f "$w/redc_audit$n.py" --timeout 450
for name in "${phase}_risk" "redc_summary$n";do
    "$cli" download -s "$s" "/content/pac18/$name.tgz" "$w/$name.tgz"
    tar -xzf "$w/$name.tgz" -C "$w/analysis"
    for f in "$w/analysis/$name/"*;do cp "$f" "$d/lf_research/redc${n}_$(basename "$f")";done
done
cat "$d/lf_research/redc${n}_counts.csv"
