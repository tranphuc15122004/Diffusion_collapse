#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/scoring_session")
for k in "$@";do [[ "$k" =~ ^[0-9]+$ ]];done
tag=ca_sweep$1
for f in "$d/leftloop/"{adaptive_opt_ca,adaptive_opt_coverage,adaptive_ca_select}.py;do
    "$cli" upload -s "$s" "$f" "/content/pac18/$f"
done
cat > "$w/$tag.py" <<PY
import subprocess,sys,os
os.chdir('/content/pac18')
with open('$tag.log','w') as log:
    subprocess.run([sys.executable,'-u','-m','experiments.reach_dev.leftloop.adaptive_ca_select','--sweep',*'$*'.split()],stdout=log,stderr=log,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True)
print(open('$tag.log').read())
PY
"$cli" exec -s "$s" -f "$w/$tag.py" --timeout 1200 || "$cli" download -s "$s" "/content/pac18/$tag.log" "$w/$tag.remote.log"
"$cli" download -s "$s" "/content/pac18/$tag.tgz" "$w/$tag.tgz"
tar -xzf "$w/$tag.tgz" -C "$w/analysis"
for file in "$w/analysis/$tag"/{summary.csv,checks.json,stress*.csv};do
    if [[ -s "$file" ]];then cp "$file" "$d/lf_research/${tag}_$(basename "$file")";fi
done
cat "$w/analysis/$tag/summary.csv"
