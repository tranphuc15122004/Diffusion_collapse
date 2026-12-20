#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/session")
tag="ca_input$1"
pack=()
for n in "$@";do
    [[ "$n" =~ ^[0-9]+$ ]]
    if [[ ! -s "$w/analysis/clock$n/stress.csv" ]];then
        mkdir -p "$w/analysis/clock$n"
        "$cli" download -s "$(cat "$w/scoring_session")" "/content/pac18/clock$n/stress.csv" "$w/analysis/clock$n/stress.csv"
    fi
    pack+=("clock$n/stress.csv")
done
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/$tag.tgz" "$d/leftloop"/adaptive*.py "$d/leftloop/audit.py" -C "$w/analysis" "${pack[@]}"
"$cli" upload -s "$s" "$w/$tag.tgz" "/content/$tag.tgz"
cat > "$w/$tag.py" <<PY
import os,tarfile,subprocess,sys
os.chdir('/content/pac18')
with tarfile.open('/content/$tag.tgz') as t:t.extractall(filter='data')
subprocess.run([sys.executable,'-m','experiments.reach_dev.leftloop.adaptive_ca_select',*'$*'.split()],env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True)
PY
"$cli" exec -s "$s" -f "$w/$tag.py" --timeout 240
"$cli" download -s "$s" "/content/pac18/ca_review$1.tgz" "$w/ca_review$1.tgz"
tar -xzf "$w/ca_review$1.tgz" -C "$w/analysis"
for f in contrast.csv summary.csv checks.json;do cp "$w/analysis/ca_review$1/$f" "$d/lf_research/ca_review${1}_$f";done
cat "$d/lf_research/ca_review${1}_summary.csv"
