#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
stage=$1
choices="$d/lf_research/redc_${stage}_choices.json"
jq -e 'length>0' "$choices" >/dev/null
pack=()
for k in $(jq -r '[.[][0]]|unique|.[]' "$choices");do
    pack+=("clock$k/stress.csv")
done
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/risk$stage.tgz" "$d/leftloop/"adaptive*.py "$d/leftloop/audit.py" -C "$w" analysis/targets_adaptive{1,2,3,4,5,6,7,8,10,11}/audit.json -C analysis "${pack[@]}"
"$cli" upload -s "$s" "$w/risk$stage.tgz" "/content/risk$stage.tgz"
cat > "$w/riskstage$stage.py" <<PY
import os,tarfile,shutil,pathlib
os.chdir('/content/pac18')
with tarfile.open('/content/risk$stage.tgz') as t:t.extractall(filter='data')
for n in [1,2,3,4,5,6,7,8,10,11]:
    dst=pathlib.Path('lf19/targets_adaptive'+str(n)+'/analysis')
    dst.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(f'analysis/targets_adaptive{n}/audit.json',dst/'audit.json')
print('Transferred risk screen')
PY
"$cli" exec -s "$s" -f "$w/riskstage$stage.py" --timeout 180
