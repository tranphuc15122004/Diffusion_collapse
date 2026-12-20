#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/scoring_session")
f=$d/leftloop/adaptive_ca_collision.py
"$cli" upload -s "$s" "$f" "/content/pac18/$f"
cat > "$w/ca_collision.py" <<PY
import subprocess,sys,os
subprocess.run([sys.executable,'-m','experiments.reach_dev.leftloop.adaptive_ca_collision'],cwd='/content/pac18',env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True)
PY
"$cli" exec -s "$s" -f "$w/ca_collision.py" --timeout 240
"$cli" download -s "$s" "/content/pac18/ca_collision.tgz" "$w/ca_collision.tgz"
tar -xzf "$w/ca_collision.tgz" -C "$w/analysis"
for src in "$w/analysis/ca_collision"/*.csv;do cp "$src" "$d/lf_research/ca_collision_$(basename "$src")";done
