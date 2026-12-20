#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/scoring_session")
n=$1
[[ "$n" =~ ^[0-9]+$ ]]
f=$d/leftloop/adaptive_risk_match.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
cat >"$w/redc_match$n.py" <<PY
import subprocess,sys,os
subprocess.run([sys.executable,'-m','experiments.reach_dev.leftloop.adaptive_risk_match','$n'],cwd='/content/pac18',env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True)
PY
"$cli" exec -s "$s" -f "$w/redc_match$n.py" --timeout 500
"$cli" download -s "$s" "/content/pac18/risk_matched$n.tgz" "$w/risk_matched$n.tgz"
tar -xzf "$w/risk_matched$n.tgz" -C "$w/analysis"
cp "$w/analysis/risk_matched$n/contrast.csv" "$d/lf_research/redc_${n}_matched.csv"
