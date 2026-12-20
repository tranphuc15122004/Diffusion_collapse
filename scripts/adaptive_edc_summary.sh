#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
r="$d/lf_research"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/session")
file="$d/leftloop/adaptive_edc_summary.py"
"$cli" upload -s "$s" "$file" /content/pac18/"$file"
"$cli" ssh -s "$s" -- bash -c 'cd /content/pac18; OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_edc_summary'
"$cli" download -s "$s" /content/pac18/edc_final.tgz "$w/edc_final.tgz"
tar -xzf "$w/edc_final.tgz" -C "$w/analysis"
for f in counts replication arms partners;do cp "$w/analysis/edc_final/$f.csv" "$r/edc_$f.csv";done
for f in all three tokens duplicates diagnostics prompts;do cp "$w/analysis/clock_report8/$f.csv" "$r/edc_$f.csv";done
for n in 7 8;do
    for f in partners pairs;do cp "$w/analysis/targets_adaptive$n/$f.csv" "$r/edc${n}_$f.csv";done
    cp "$w/analysis/targets_adaptive${n}_effects/effects.csv" "$r/edc${n}_effects.csv"
done
