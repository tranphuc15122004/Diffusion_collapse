#!/usr/bin/env bash
# Run all paired metrics on the Colab runtime containing the direct traces.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
r=$d/lf_research
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
n=$1
[[ "$n" =~ ^[0-9]+$ ]]
phase=targets_adaptive$n
retry_ca_audit(){
    for i in 1 2 3;do if "$cli" "$@" </dev/null;then return 0;fi;sleep 5;done
    return 1
}
cat > "$w/ca_audit$n.py" <<PY
import subprocess,sys,os,json
os.chdir('/content/pac18')
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',LF_AUDIT_PHASE='$phase')
assert json.load(open('lf19/$phase/progress.json'))['state']=='DONE'
for args in [['experiments/reach_dev/leftloop/audit.py'],['-m','experiments.reach_dev.leftloop.adaptive_effect','$phase'],['-m','experiments.reach_dev.leftloop.adaptive_report','$n'],['-m','experiments.reach_dev.leftloop.adaptive_edc_eval','$phase']]:
    subprocess.run([sys.executable,*args],env=env,check=True)
PY
retry_ca_audit exec -s "$s" -f "$w/ca_audit$n.py" --timeout 450
for file in lf_audit.tar.gz "${phase}_effects.tgz" "clock_report$n.tgz" "${phase}_edc.tgz";do
    retry_ca_audit download -s "$s" "/content/pac18/$file" "$w/ca${n}_$file"
    tar -xzf "$w/ca${n}_$file" -C "$w/analysis"
done
for src in "$w/analysis/$phase/"{partners,pairs,goals}.csv "$w/analysis/${phase}_effects/effects.csv" "$w/analysis/clock_report$n/"{three,all,duplicates,diagnostics,tokens}.csv "$w/analysis/${phase}_edc/"{ablation.csv,checks.json};do
    cp "$src" "$r/ca${n}_$(basename "$src")"
done
grep '^three,' "$r/ca${n}_partners.csv"
