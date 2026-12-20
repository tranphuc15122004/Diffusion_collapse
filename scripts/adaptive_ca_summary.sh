#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
n=$1
[[ "$n" =~ ^[0-9]+$ ]]
f=$d/leftloop/adaptive_ca_summary.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
cat > "$w/ca_summary$n.py" <<PY
import subprocess,sys,os
subprocess.run([sys.executable,'-m','experiments.reach_dev.leftloop.adaptive_ca_summary','$n'],cwd='/content/pac18',env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True)
PY
"$cli" exec -s "$s" -f "$w/ca_summary$n.py" --timeout 180
"$cli" download -s "$s" "/content/pac18/ca_summary$n.tgz" "$w/ca_summary$n.tgz"
tar -xzf "$w/ca_summary$n.tgz" -C "$w/analysis"
for src in "$w/analysis/ca_summary$n"/*.csv;do
    cp "$src" "$d/lf_research/ca_summary${n}_$(basename "$src")"
done
