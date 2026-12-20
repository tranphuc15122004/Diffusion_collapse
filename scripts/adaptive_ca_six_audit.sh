#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
phase=targets_adaptive_ca6all
cat > "$w/ca_six_audit.py" <<PY
import os,subprocess,sys,json
os.chdir('/content/pac18')
assert json.load(open('lf19/$phase/progress.json'))['state']=='DONE'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',LF_AUDIT_PHASE='$phase')
for args in [['experiments/reach_dev/leftloop/audit.py'],['-m','experiments.reach_dev.leftloop.adaptive_ca_six']]:
    subprocess.run([sys.executable,*args],env=env,check=True)
PY
"$cli" exec -s "$s" -f "$w/ca_six_audit.py" --timeout 400
for name in lf_audit.tar.gz ca_six.tgz;do
    "$cli" download -s "$s" "/content/pac18/$name" "$w/ca6_$name"
    tar -xzf "$w/ca6_$name" -C "$w/analysis"
done
for f in "$w/analysis/$phase/"{partners,pairs,goals,summary,seeds}.csv "$w/analysis/ca_six/"*.csv;do
    cp "$f" "$d/lf_research/ca_six_$(basename "$f")"
done
cat "$d/lf_research/ca_six_results.csv"
