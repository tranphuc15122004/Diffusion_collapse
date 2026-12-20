#!/usr/bin/env python3
"""Corpus geometric-mean perplexity (Mistral-7B-v0.3) per arm from `--mode ppl` output, with the rule of
docs/current/PHASE_B_CONFIRM.md: topk is flagged "fluency not confirmed" if its PPL exceeds 2x that of `default`.

    python scripts/analyze_ppl_confirm.py results/phase_b_confirm/ppl_nll_confirm.json [--prefix pbc]

Per-question NLLs are averaged over the questions every listed arm has (paired); the CI is a bootstrap over questions.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("path", type=Path)
parser.add_argument("--prefix", default="pbc")
args = parser.parse_args()
data = json.loads(args.path.read_text())
rng = np.random.default_rng(0)
ARMS = ("default", "raw_t1", "topk", "topk_gate", "topk_noise", "topk_gate_noise", "pa_default", "on_on", "ltr_t1head", "semi_ar")
report = {}
for family in ("dream", "llada"):
    runs = {a: data[f"{args.prefix}_{family}_{a}"] for a in ARMS if f"{args.prefix}_{family}_{a}" in data}
    questions = sorted(set.intersection(*[set(v) for v in runs.values()]))
    nll = {a: np.array([runs[a][q] for q in questions]) for a in runs}
    idx = rng.integers(0, len(questions), size=(5000, len(questions)))
    print(f"\n== {family}: {len(questions)} questions (all, natural-short included)")
    rows = {}
    for a in runs:
        boot = np.exp(nll[a][idx].mean(1))
        rows[a] = dict(ppl=float(math.exp(nll[a].mean())), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
        print(f"  {a:16s} PPL {rows[a]['ppl']:7.2f} [{rows[a]['ci'][0]:6.2f},{rows[a]['ci'][1]:6.2f}]")
    ratio = rows["topk"]["ppl"] / rows["default"]["ppl"]
    boot_ratio = np.exp(nll["topk"][idx].mean(1) - nll["default"][idx].mean(1))
    print(f"  topk / default = {ratio:.2f} [{np.percentile(boot_ratio, 2.5):.2f},{np.percentile(boot_ratio, 97.5):.2f}]"
          f" -> {'fluency NOT confirmed (> 2x)' if ratio > 2 else 'within the 2x rule'}")
    report[family] = dict(arms=rows, topk_over_default=ratio)
out = args.path.with_name(args.path.stem.replace("nll", "report") + ".json")
out.write_text(json.dumps(report, indent=2)); print(f"wrote {out}")
