#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/scoring_session")
for k in "$@";do [[ "$k" =~ ^[0-9]+$ ]]; done
tag="ca$1"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/$tag.tgz" "$d/leftloop"/adaptive_opt*.py "$d/leftloop/adaptive_edc_eval.py"
"$cli" upload -s "$s" "$w/$tag.tgz" "/content/$tag.tgz"
cat >"$w/$tag.py" <<PY
import os,subprocess,tarfile
os.chdir('/content/pac18')
with tarfile.open('/content/$tag.tgz') as t:t.extractall(filter='data')
from concurrent.futures import ThreadPoolExecutor
def launch(k):
    with open('clock'+k+'.log','w') as log:
        subprocess.run(['python3','-u','-m','experiments.reach_dev.leftloop.adaptive_opt_screen',k],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=log,check=True)
    print(open('clock'+k+'/counts.json').read())
with ThreadPoolExecutor(2) as pool:list(pool.map(launch,"$*".split()))
PY
rc=0
"$cli" exec -s "$s" -f "$w/$tag.py" --timeout 1400 || rc=$?
for k in "$@";do
    if "$cli" download -s "$s" "/content/pac18/clock$k.tgz" "$w/clock$k.tgz";then
        tar -xzf "$w/clock$k.tgz" -C "$w/analysis"
    else
        "$cli" download -s "$s" "/content/pac18/clock$k.log" "$w/clock$k.log"
        tail -10 "$w/clock$k.log"
        rc=2
    fi
done
exit $rc
