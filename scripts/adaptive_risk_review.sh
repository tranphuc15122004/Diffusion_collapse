#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/scoring_session")
tag=risk_review$1
for k in "$@";do [[ "$k" =~ ^[0-9]+$ ]];done
f=$d/leftloop/adaptive_risk_review.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
cat >"$w/$tag.py" <<PY
import subprocess,sys,os
os.chdir('/content/pac18')
with open('$tag.log','w') as log:
    rc=subprocess.call([sys.executable,'-u','-m','experiments.reach_dev.leftloop.adaptive_risk_review',*'$*'.split()],stdout=log,stderr=log,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
print(rc,open('$tag.log').read()[-1200:])
assert rc==0
PY
"$cli" exec -s "$s" -f "$w/$tag.py" --timeout 1500
bash scripts/adaptive_risk_collect.sh "$@"
