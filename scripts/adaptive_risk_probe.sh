#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/scoring_session")
f=$d/leftloop/adaptive_opt_risk.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
cat > "$w/redc_probe.py" <<'PY'
import os,sys,subprocess
os.chdir('/content/pac18')
p=subprocess.run([sys.executable,'-m','experiments.reach_dev.leftloop.adaptive_opt_risk'],env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
print(p.returncode,p.stdout,p.stderr[-800:])
p.check_returncode()
PY
"$cli" exec -s "$s" -f "$w/redc_probe.py" --timeout 180
"$cli" download -s "$s" /content/pac18/redc_probe.tgz "$w/redc_probe.tgz"
tar -xzf "$w/redc_probe.tgz" -C "$w/analysis"
cp "$w/analysis/redc_probe/signals.csv" "$d/lf_research/redc_signals.csv"
